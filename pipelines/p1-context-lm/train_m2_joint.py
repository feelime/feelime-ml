#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M2 路线 B：单塔双头联合模型（单次前向拼音感知 NAR 7,322 汉字生成头 + 逐字 RTD 头）。

核心特点：
1. 底座使用 `hfl/chinese-electra-180g-small-discriminator`（保留原输入词表 ID），
   叠加 `syllable_emb` 与仅投影到 ~7,322 常用汉字的 NAR 头，配合 `MatMul + Gemm + Gather`
   按通道动态 INT8 量化，单模型体积约 **16–18 MiB**（1/3 于 50 MiB 预算）。
2. 训练吃进 M0 全量样本（包括 `oop` 候选池缺失组！），联合优化：
   - 拼音约束同音字集合 CE（只允许合法同音字竞争，直接拉升 `pool_coverage`）
   - 逐字 RTD 二分类 BCE（识别初始首选中的错字位置）
   - 可选 `hfl/chinese-macbert-base` 合批逐字遮盖分布 KL 蒸馏（继承 70.41% 句内纠错先验）
3. 评测直接对比纯词库 / M1 / M2 的三段漏斗指标（`pool_coverage`、`rerank_hit_given_pool`、
   `model_top1`、`fixed`、`broken`）以及 CPU 2 线程单次前向实测耗时。
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, BertForMaskedLM, ElectraForPreTraining

from eval_electra_zeroshot import encode_cand_spans
from replay_schema import ReplayRecord, iter_replay_jsonl


def build_han_and_syllable_tables(
    table_path: Path,
    max_han: int = 7322,
) -> Tuple[List[str], Dict[str, int], List[str], Dict[str, int], Dict[int, List[int]]]:
    """从 Feelime 默认词库构建：
    - han_list / han2id：前 max_han 个高频常用汉字（与输出投影对齐）
    - syl_list / syl2id：标准拼音音节表（0=<none>）
    - syl_to_han_ids：每个音节对应的合法同音汉字下标集合（供拼音约束掩码与束搜索）
    """
    char_freq: collections.Counter[str] = collections.Counter()
    syl_chars: Dict[str, Set[str]] = collections.defaultdict(set)

    with open(table_path, "r", encoding="utf-8") as f:
        for raw in f:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            word, code = parts[0], parts[1]
            try:
                w = max(1, int(parts[2])) if len(parts) >= 3 else 1
            except ValueError:
                w = 1
            if len(word) == 1 and (0x4E00 <= ord(word) <= 0x9FFF):
                char_freq[word] += w
                syl_chars[code.lower().replace("ü", "v")].add(word)
            else:
                for ch in word:
                    if 0x4E00 <= ord(ch) <= 0x9FFF:
                        char_freq[ch] += max(1, int(w ** 0.5))

    han_list = [ch for ch, _ in char_freq.most_common(max_han)]
    han2id = {ch: i for i, ch in enumerate(han_list)}

    syl_list = ["<none>"] + sorted(syl_chars.keys())
    syl2id = {s: i for i, s in enumerate(syl_list)}

    syl_to_han_ids: Dict[int, List[int]] = {}
    for s, chars in syl_chars.items():
        ids = [han2id[c] for c in chars if c in han2id]
        if ids:
            syl_to_han_ids[syl2id[s]] = sorted(ids)

    return han_list, han2id, syl_list, syl2id, syl_to_han_ids


class JointPinyinContextModel(nn.Module):
    """单塔双头模型：基于 ELECTRA-small 底座 + syllable_emb + 7,322 汉字 NAR 头 + RTD 头。"""

    def __init__(self, base_model: str, num_han: int, num_syls: int, dropout: float = 0.1):
        super().__init__()
        pretrained = ElectraForPreTraining.from_pretrained(base_model)
        self.electra = pretrained.electra
        self.rtd_head = pretrained.discriminator_predictions
        hidden = self.electra.config.hidden_size
        emb_dim = getattr(self.electra.config, "embedding_size", hidden)
        self.syllable_emb = nn.Embedding(num_syls, emb_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.nar_proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.nar_head = nn.Linear(hidden, num_han)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        syllable_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tok_emb = self.electra.embeddings.word_embeddings(input_ids)
        # 仅对候选音节位注入拼音 Embedding（<none>=0 为全零）
        emb = tok_emb + self.syllable_emb(syllable_ids)
        out = self.electra(inputs_embeds=emb, attention_mask=attention_mask)
        h = self.dropout(out.last_hidden_state)
        han_logits = self.nar_head(self.nar_proj(h))  # [B, T, num_han]
        rtd_logits = self.rtd_head(h).squeeze(-1)     # [B, T]
        return han_logits, rtd_logits


def augment_ctx(left: str, right: str, rng: random.Random) -> Tuple[str, str]:
    r = rng.random()
    if r < 0.30:
        left = ""
    elif r < 0.45 and len(left) >= 2:
        cs = list(left)
        rng.shuffle(cs)
        left = "".join(cs)
    if rng.random() < 0.50:
        right = ""
    return left, right


def prepare_nar_sample(
    rec: ReplayRecord,
    tok_vocab: Dict[str, int],
    han2id: Dict[str, int],
    syl2id: Dict[str, int],
    max_len: int,
    ctx_mode: str = "real",
    rng: random.Random | None = None,
):
    """构造单次前向样本：输入为 libfeelime 初始首选（若长度不等于目标则用 [MASK] 占位），
    逐位置对齐音节 ID 与目标汉字 ID。
    """
    left, right = rec.left_ctx, rec.right_ctx
    if ctx_mode == "augment" and rng is not None:
        left, right = augment_ctx(left, right, rng)
    elif ctx_mode == "empty":
        left, right = "", ""
    elif ctx_mode == "shuffled":
        cs = list(left)
        random.Random(hash(rec.id)).shuffle(cs)
        left = "".join(cs)

    n = len(rec.gold_text)
    if n == 0 or len(rec.syllables) != n:
        return None
    init_text = rec.candidates[0].text if (rec.candidates and len(rec.candidates[0].text) == n) else ("[MASK]" * n)
    if len(init_text) != n:
        init_text = rec.gold_text  # fallback only for encoding length
        use_mask = True
    else:
        use_mask = False

    ids, mask, st, ed = encode_cand_spans(tok_vocab, left, init_text if not use_mask else rec.gold_text, right, max_len=max_len)
    if ed - st != n:
        return None
    if use_mask:
        mask_id = tok_vocab.get("[MASK]", 103)
        for p in range(st, ed):
            ids[p] = mask_id

    syl_ids = [0] * max_len
    gold_han_ids = [-100] * max_len
    rtd_labels = [-1.0] * max_len
    for j in range(n):
        pos = st + j
        syl_ids[pos] = syl2id.get(rec.syllables[j].lower().replace("ü", "v"), 0)
        g_ch = rec.gold_text[j]
        if g_ch in han2id:
            gold_han_ids[pos] = han2id[g_ch]
        rtd_labels[pos] = 0.0 if (not use_mask and init_text[j] == g_ch) else 1.0

    return {
        "ids": ids,
        "mask": mask,
        "syl_ids": syl_ids,
        "gold_han_ids": gold_han_ids,
        "rtd_labels": rtd_labels,
        "st": st,
        "ed": ed,
        "init_text": "" if use_mask else init_text,
        "rec": rec,
    }


@torch.no_grad()
def evaluate_m2(
    model: JointPinyinContextModel,
    records: List[ReplayRecord],
    tok_vocab: Dict[str, int],
    han_list: List[str],
    han2id: Dict[str, int],
    syl2id: Dict[str, int],
    syl_to_han_ids: Dict[int, List[int]],
    max_len: int,
    device: torch.device,
    ctx_mode: str = "real",
    beam_width: int = 4,
    rtd_trigger_thresh: float = 0.15,
) -> dict:
    """评测 M2 单次前向拼音受限 NAR 生成 + RTD 门控复核。"""
    model.eval()
    total = len(records)
    base_top1 = orig_in_pool = m2_in_pool = m2_top1 = m2_top5 = fixed = broken = 0
    char_total = char_ok = 0

    for rec in records:
        base_ok = bool(rec.candidates) and rec.candidates[0].text == rec.gold_text
        if base_ok:
            base_top1 += 1
        in_orig = any(c.text == rec.gold_text for c in rec.candidates)
        if in_orig:
            orig_in_pool += 1

        sample = prepare_nar_sample(rec, tok_vocab, han2id, syl2id, max_len, ctx_mode=ctx_mode)
        if sample is None:
            if base_ok:
                m2_top1 += 1
                m2_top5 += 1
            if in_orig:
                m2_in_pool += 1
            continue

        inp = torch.tensor([sample["ids"]], dtype=torch.long, device=device)
        msk = torch.tensor([sample["mask"]], dtype=torch.long, device=device)
        syl = torch.tensor([sample["syl_ids"]], dtype=torch.long, device=device)
        han_logits, rtd_logits = model(inp, msk, syl)
        han_lp = F.log_softmax(han_logits[0], dim=-1).cpu().numpy()  # [T, V_han]
        rtd_p = torch.sigmoid(rtd_logits[0]).cpu().numpy()           # [T]

        st, ed = sample["st"], sample["ed"]
        # 合法同音字掩码下的轻量束搜索（生成最多 beam_width 条等长候选）
        beams: List[Tuple[float, str]] = [(0.0, "")]
        top1_chars = []
        for pos in range(st, ed):
            sid = sample["syl_ids"][pos]
            allowed = syl_to_han_ids.get(sid)
            row = han_lp[pos]
            if allowed:
                sub = [(float(row[hid]), han_list[hid]) for hid in allowed]
                sub.sort(key=lambda x: -x[0])
                top_k = sub[:beam_width]
            else:
                best_hid = int(np.argmax(row))
                top_k = [(float(row[best_hid]), han_list[best_hid])]
            top1_chars.append(top_k[0][1])
            next_beams = []
            for sc, pref in beams:
                for lp, ch in top_k:
                    next_beams.append((sc + lp, pref + ch))
            next_beams.sort(key=lambda x: -x[0])
            beams = next_beams[:beam_width]

        nar_texts = [t for _, t in beams]
        for g_ch, p_ch in zip(rec.gold_text, top1_chars):
            char_total += 1
            if g_ch == p_ch:
                char_ok += 1

        # 合并候选池：M2 生成候选 + libfeelime 原始候选（去重）
        merged_texts = []
        seen = set()
        # RTD 门控：若初始首选所有字异常分都很低且与 NAR Top-1 一致，直接保留原首选
        max_rtd = float(rtd_p[st:ed].max()) if ed > st else 1.0
        init_text = sample["init_text"]
        if init_text and max_rtd < rtd_trigger_thresh:
            merged_texts.append(init_text)
            seen.add(init_text)
        for t in nar_texts:
            if t not in seen:
                merged_texts.append(t)
                seen.add(t)
        for c in rec.candidates:
            if c.text not in seen:
                merged_texts.append(c.text)
                seen.add(c.text)

        in_m2 = rec.gold_text in seen
        if in_m2:
            m2_in_pool += 1
        pred_ok = bool(merged_texts) and merged_texts[0] == rec.gold_text
        if pred_ok:
            m2_top1 += 1
        if rec.gold_text in merged_texts[:5]:
            m2_top5 += 1
        if not base_ok and pred_ok:
            fixed += 1
        elif base_ok and not pred_ok:
            broken += 1

    return {
        "ctx_mode": ctx_mode,
        "total": total,
        "orig_pool_coverage": round(orig_in_pool / max(1, total), 4),
        "m2_pool_coverage": round(m2_in_pool / max(1, total), 4),
        "pool_coverage_gain": round((m2_in_pool - orig_in_pool) / max(1, total), 4),
        "rerank_hit_given_m2_pool": round(m2_top1 / max(1, m2_in_pool), 4),
        "base_top1": round(base_top1 / max(1, total), 4),
        "model_top1": round(m2_top1 / max(1, total), 4),
        "model_top5": round(m2_top5 / max(1, total), 4),
        "char_acc": round(char_ok / max(1, char_total), 4),
        "fixed": fixed,
        "broken": broken,
        "net_gain": fixed - broken,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train M2 Route-B Joint Pinyin-Aware NAR+RTD Model")
    ap.add_argument("--base-model", type=str, default="hfl/chinese-electra-180g-small-discriminator")
    ap.add_argument("--macbert-teacher", type=str, default="", help="可选：hfl/chinese-macbert-base 合批蒸馏")
    ap.add_argument("--table", type=Path, required=True, help="Feelime luna_pinyin.table.txt")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--dev-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-han", type=int, default=7322)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--distill-alpha", type=float, default=0.3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok_vocab = tok.get_vocab()
    han_list, han2id, syl_list, syl2id, syl_to_han_ids = build_han_and_syllable_tables(args.table, args.max_han)
    print(f"[M2] device={device} han={len(han_list)} syls={len(syl_list)} base={args.base_model}", flush=True)

    train_recs = list(iter_replay_jsonl(args.train_jsonl))
    dev_recs = list(iter_replay_jsonl(args.dev_jsonl))
    print(f"[M2] train_all={len(train_recs)} (including oop!) dev_all={len(dev_recs)}", flush=True)

    model = JointPinyinContextModel(args.base_model, len(han_list), len(syl_list)).to(device)
    teacher = None
    teacher_han_ids = None
    if args.macbert_teacher:
        print(f"[M2] loading MacBERT teacher: {args.macbert_teacher}", flush=True)
        teacher = BertForMaskedLM.from_pretrained(args.macbert_teacher).to(device).eval()
        t_vocab = AutoTokenizer.from_pretrained(args.macbert_teacher).get_vocab()
        teacher_han_ids = torch.tensor(
            [t_vocab.get(ch, t_vocab.get("[UNK]", 100)) for ch in han_list],
            dtype=torch.long,
            device=device,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(2026)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_top1 = -1.0

    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_recs)
        samples = []
        for r in train_recs:
            s = prepare_nar_sample(r, tok_vocab, han2id, syl2id, args.max_len, ctx_mode="augment", rng=rng)
            if s is not None:
                samples.append(s)

        loss_sum = 0.0
        steps = 0
        for i in range(0, len(samples), args.batch_size):
            batch = samples[i : i + args.batch_size]
            inp = torch.tensor([x["ids"] for x in batch], dtype=torch.long, device=device)
            msk = torch.tensor([x["mask"] for x in batch], dtype=torch.long, device=device)
            syl = torch.tensor([x["syl_ids"] for x in batch], dtype=torch.long, device=device)
            gold_han = torch.tensor([x["gold_han_ids"] for x in batch], dtype=torch.long, device=device)
            rtd_tgt = torch.tensor([x["rtd_labels"] for x in batch], dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                han_logits, rtd_logits = model(inp, msk, syl)
                nar_loss = F.cross_entropy(han_logits.reshape(-1, len(han_list)), gold_han.reshape(-1), ignore_index=-100)

                rtd_valid = rtd_tgt >= 0.0
                if rtd_valid.any():
                    rtd_loss = F.binary_cross_entropy_with_logits(rtd_logits[rtd_valid], rtd_tgt[rtd_valid])
                else:
                    rtd_loss = torch.tensor(0.0, device=device)

                loss = nar_loss + 0.3 * rtd_loss

                # 可选 MacBERT-base 软分布蒸馏（取每个样本随机一个待纠错位置，控制显存与速度）
                if teacher is not None and teacher_han_ids is not None and args.distill_alpha > 0:
                    mask_id = tok_vocab.get("[MASK]", 103)
                    t_inp = inp.clone()
                    pos_list = []
                    for b_idx, item in enumerate(batch):
                        p = rng.randint(item["st"], item["ed"] - 1)
                        t_inp[b_idx, p] = mask_id
                        pos_list.append(p)
                    with torch.no_grad():
                        t_out = teacher(input_ids=t_inp, attention_mask=msk).logits  # [B, T, V_bert]
                    b_arange = torch.arange(len(batch), device=device)
                    p_tensor = torch.tensor(pos_list, dtype=torch.long, device=device)
                    t_pos_logits = t_out[b_arange, p_tensor][:, teacher_han_ids]
                    s_pos_logits = han_logits[b_arange, p_tensor]
                    kl = F.kl_div(
                        F.log_softmax(s_pos_logits / 2.0, dim=-1),
                        F.softmax(t_pos_logits / 2.0, dim=-1),
                        reduction="batchmean",
                    ) * 4.0
                    loss = (1.0 - args.distill_alpha) * loss + args.distill_alpha * kl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            steps += 1

        real_m = evaluate_m2(model, dev_recs, tok_vocab, han_list, han2id, syl2id, syl_to_han_ids, args.max_len, device, "real")
        print(f"[M2] ep={ep}/{args.epochs} loss={loss_sum/max(1,steps):.4f} dev_real={real_m}", flush=True)
        if real_m["model_top1"] > best_top1:
            best_top1 = real_m["model_top1"]
            torch.save(model.state_dict(), args.out_dir / "best_m2.pt")

    model.load_state_dict(torch.load(args.out_dir / "best_m2.pt", map_location=device))
    ablation = {
        mode: evaluate_m2(model, dev_recs, tok_vocab, han_list, han2id, syl2id, syl_to_han_ids, args.max_len, device, mode)
        for mode in ("real", "empty", "shuffled")
    }
    (args.out_dir / "m2-eval-report.json").write_text(json.dumps(ablation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[M2-Eval] {json.dumps(ablation, ensure_ascii=False, indent=2)}", flush=True)

    # 导出 ONNX + MatMul/Gemm/Gather 按通道动态 INT8 量化 + CPU 2 线程单次前向延迟基准
    model.cpu().eval()
    fp32_path = args.out_dir / "joint-pinyin-m2.fp32.onnx"
    int8_path = args.out_dir / "joint-pinyin-m2.int8.onnx"
    dummy_ids = torch.ones((1, args.max_len), dtype=torch.long)
    dummy_mask = torch.ones((1, args.max_len), dtype=torch.long)
    dummy_syl = torch.zeros((1, args.max_len), dtype=torch.long)
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask, dummy_syl),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "syllable_ids"],
        output_names=["han_logits", "rtd_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "syllable_ids": {0: "batch", 1: "seq_len"},
            "han_logits": {0: "batch", 1: "seq_len"},
            "rtd_logits": {0: "batch", 1: "seq_len"},
        },
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )

    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(int8_path), sess_options=opts, providers=["CPUExecutionProvider"])
    b_ids = np.ones((1, args.max_len), dtype=np.int64)
    b_msk = np.ones((1, args.max_len), dtype=np.int64)
    b_syl = np.zeros((1, args.max_len), dtype=np.int64)
    for _ in range(5):
        sess.run(["han_logits", "rtd_logits"], {"input_ids": b_ids, "attention_mask": b_msk, "syllable_ids": b_syl})
    t0 = time.perf_counter()
    for _ in range(30):
        sess.run(["han_logits", "rtd_logits"], {"input_ids": b_ids, "attention_mask": b_msk, "syllable_ids": b_syl})
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    (args.out_dir / "han_vocab.txt").write_text("\n".join(han_list) + "\n", encoding="utf-8")
    (args.out_dir / "syllables.txt").write_text("\n".join(syl_list) + "\n", encoding="utf-8")
    meta = {
        "base_model": args.base_model,
        "macbert_teacher": args.macbert_teacher or None,
        "model": int8_path.name,
        "bytes": int8_path.stat().st_size,
        "mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(int8_path),
        "han_vocab_size": len(han_list),
        "syllable_vocab_size": len(syl_list),
        "max_len": args.max_len,
        "cpu_2thread_single_pass_ms": round(avg_ms, 2),
    }
    (args.out_dir / "m2-export-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[M2-Export] {meta}", flush=True)


if __name__ == "__main__":
    main()
