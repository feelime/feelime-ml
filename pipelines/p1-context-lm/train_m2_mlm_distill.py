#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M2 v0.5.1：基于预训练中文小 MLM（MiniRBT-h256）+ MacBERT 蒸馏的 7,322 简体汉字逐字打分器。

针对 Issue #1 端侧复测 5 大根因的彻底重构：
1. 放弃在 ELECTRA 上从零初始化 7,322 维分类头，改用 `hfl/minirbt-h256` 预训练 MLM 底座，
   直接从预训练 MLM decoder 切片出 7,322 个纯简体汉字权重（开局即高准确率，不与 M1 RTD 互伤）；
2. 彻底去掉端侧不可用的标准答案 `syllable_ids` 输入，仅输入 `[CLS] left + init_text + right [SEP]`，
   与端侧 `libfeelime fe_masked` 束搜索接口 100% 对齐；
3. 真正实现**同音字集合内掩码 CE**（仅在合法同音简体字集合上计算主损失，辅以 0.25 权重全字表 CE
   与 `hfl/chinese-macbert-base` 逐字 KL 蒸馏），对 `init_text != gold` 错字位施加 2.0× 加权；
4. 严格落实三端导出规范：纯浮点 `attention_mask`、`LayerNorm.eps >= 1e-5`、`GELU(tanh)`，
   一次导出 CPU 动态 INT8 + WebGPU 动态 FP16 + NPU 静态 `1x32` FP32，零 `Erf / Where / Equal`。
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer

from export_3backend import export_three_backends
from model_context import MiniRbtMaskedScorer
from opencc_t2s import OpenCCT2S
from replay_schema import ReplayRecord, iter_replay_jsonl


def build_simplified_han_vocab(
    tok_vocab: Dict[str, int],
    t2s: OpenCCT2S,
    max_han: int = 7322,
) -> Tuple[List[str], List[int], Dict[str, int], Dict[str, List[int]]]:
    """从 tokenizer 词表中提取纯简体常用汉字及其原词表 ID 与同音字映射表。"""
    from pypinyin import Style, pinyin  # type: ignore

    han_chars: List[str] = []
    han_tok_ids: List[int] = []
    seen: Set[str] = set()

    # 按原词表 ID 升序遍历（BERT/MiniRBT 词表中高频简体字排在前面）
    for tok, tid in sorted(tok_vocab.items(), key=lambda x: x[1]):
        if len(tok) != 1 or not ("\u4e00" <= tok <= "\u9fff"):
            continue
        if t2s.active and t2s.has_residual_traditional(tok):
            continue
        if tok in seen:
            continue
        seen.add(tok)
        han_chars.append(tok)
        han_tok_ids.append(tid)
        if len(han_chars) >= max_han:
            break

    han2id = {ch: i for i, ch in enumerate(han_chars)}
    syl_to_han_ids: Dict[str, List[int]] = {}
    for idx, ch in enumerate(han_chars):
        pys = pinyin(ch, style=Style.NORMAL, heteronym=True, errors="ignore")
        if not pys or not pys[0]:
            continue
        for py in pys[0]:
            s = py.lower().replace("ü", "v")
            syl_to_han_ids.setdefault(s, []).append(idx)

    return han_chars, han_tok_ids, han2id, syl_to_han_ids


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


def corrupt_with_homophone(
    gold: str,
    syls: List[str],
    han_chars: List[str],
    syl_to_han_ids: Dict[str, List[int]],
    rng: random.Random,
    prob: float = 0.35,
) -> str:
    """当词库初排完全正确时，以一定概率用同音字替换其中 1–2 个字构造纠错训练样本。"""
    chars = list(gold)
    for i, (ch, syl) in enumerate(zip(gold, syls)):
        if rng.random() < prob:
            cands = [han_chars[h] for h in syl_to_han_ids.get(syl, []) if han_chars[h] != ch]
            if cands:
                chars[i] = rng.choice(cands[:12])
    return "".join(chars)


def encode_mlm_sample(
    rec: ReplayRecord,
    tok_vocab: Dict[str, int],
    han_chars: List[str],
    han2id: Dict[str, int],
    syl_to_han_ids: Dict[str, List[int]],
    max_len: int,
    ctx_mode: str = "real",
    rng: random.Random | None = None,
) -> dict | None:
    gold = rec.gold_text
    if len(rec.syllables) != len(gold) or len(gold) < 2:
        return None
    if any(ch not in han2id for ch in gold):
        return None

    left, right = rec.left_ctx, rec.right_ctx
    if ctx_mode == "augment" and rng is not None:
        left, right = augment_ctx(left, right, rng)
    elif ctx_mode == "empty":
        left, right = "", ""
    elif ctx_mode == "shuffled":
        cs = list(left)
        random.Random(hash(rec.id)).shuffle(cs)
        left = "".join(cs)

    # 真实端侧输入：使用 libfeelime 首选 init_text（长度匹配时），否则用同音字扰动/原串
    init_text = rec.candidates[0].text if (rec.candidates and len(rec.candidates[0].text) == len(gold)) else ""
    if ctx_mode == "augment" and rng is not None:
        if not init_text or (init_text == gold and rng.random() < 0.65):
            init_text = corrupt_with_homophone(gold, rec.syllables, han_chars, syl_to_han_ids, rng)
    elif not init_text:
        init_text = gold

    cls_id = tok_vocab.get("[CLS]", 101)
    sep_id = tok_vocab.get("[SEP]", 102)
    unk_id = tok_vocab.get("[UNK]", 100)

    budget = max(0, max_len - 2 - len(gold))
    l_keep = min(len(left), max(0, budget - min(len(right), 8)))
    r_keep = min(len(right), max(0, budget - l_keep))

    l_ids = [tok_vocab.get(ch, unk_id) for ch in left[-l_keep:]] if l_keep > 0 else []
    c_ids = [tok_vocab.get(ch, unk_id) for ch in init_text]
    r_ids = [tok_vocab.get(ch, unk_id) for ch in right[:r_keep]] if r_keep > 0 else []

    ids = [cls_id] + l_ids + c_ids + r_ids + [sep_id]
    st = 1 + len(l_ids)
    ed = st + len(gold)
    if ed > max_len:
        return None

    return {
        "input_ids": ids,
        "st": st,
        "ed": ed,
        "gold_han_ids": [han2id[ch] for ch in gold],
        "is_err": [1 if a != b else 0 for a, b in zip(init_text, gold)],
        "syllables": rec.syllables,
        "init_text": init_text,
        "gold_text": gold,
    }


@torch.no_grad()
def evaluate_m2_mlm(
    model: MiniRbtMaskedScorer,
    records: List[ReplayRecord],
    tok_vocab: Dict[str, int],
    han_chars: List[str],
    han2id: Dict[str, int],
    syl_to_han_ids: Dict[str, List[int]],
    max_len: int,
    device: torch.device,
    ctx_mode: str = "real",
) -> dict:
    model.eval()
    pad_id = tok_vocab.get("[PAD]", 0)
    total_chars = correct_chars = 0
    err_chars = fixed_err_chars = 0
    ok_chars = kept_ok_chars = 0
    sent_total = sent_exact = base_exact = 0

    for rec in records:
        item = encode_mlm_sample(rec, tok_vocab, han_chars, han2id, syl_to_han_ids, max_len, ctx_mode=ctx_mode)
        if item is None:
            continue
        ids = item["input_ids"]
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        msk = torch.ones((1, len(ids)), dtype=torch.float32, device=device)
        logits = model(inp, msk)[0]  # [T, num_han]

        pred_chars = []
        for offset, (g_hid, syl, is_e) in enumerate(zip(item["gold_han_ids"], item["syllables"], item["is_err"])):
            pos = item["st"] + offset
            allowed = syl_to_han_ids.get(syl)
            if allowed:
                sub = logits[pos, allowed]
                pred_hid = allowed[int(sub.argmax().item())]
            else:
                pred_hid = int(logits[pos].argmax().item())
            pred_chars.append(han_chars[pred_hid])
            hit = pred_hid == g_hid
            total_chars += 1
            if hit:
                correct_chars += 1
            if is_e:
                err_chars += 1
                if hit:
                    fixed_err_chars += 1
            else:
                ok_chars += 1
                if hit:
                    kept_ok_chars += 1

        sent_total += 1
        if item["init_text"] == item["gold_text"]:
            base_exact += 1
        if "".join(pred_chars) == item["gold_text"]:
            sent_exact += 1

    return {
        "ctx_mode": ctx_mode,
        "sentences": sent_total,
        "base_sent_exact": round(base_exact / max(1, sent_total), 4),
        "mlm_homophone_sent_exact": round(sent_exact / max(1, sent_total), 4),
        "homophone_char_acc": round(correct_chars / max(1, total_chars), 4),
        "err_char_fix_rate": round(fixed_err_chars / max(1, err_chars), 4),
        "ok_char_keep_rate": round(kept_ok_chars / max(1, ok_chars), 4),
        "err_chars_total": err_chars,
        "fixed_err_chars": fixed_err_chars,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train M2 v0.5.1 MiniRBT-h256 Simplified MLM Scorer with MacBERT Distillation")
    ap.add_argument("--base-model", type=str, default="hfl/minirbt-h256")
    ap.add_argument("--macbert-teacher", type=str, default="hfl/chinese-macbert-base")
    ap.add_argument("--opencc-dir", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--dev-jsonl", type=Path, required=True)
    ap.add_argument("--blind-jsonl", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--distill-alpha", type=float, default=0.35)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t2s = OpenCCT2S(args.opencc_dir)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok_vocab = tok.get_vocab()
    han_chars, han_tok_ids, han2id, syl_to_han_ids = build_simplified_han_vocab(tok_vocab, t2s, max_han=7322)
    syl_list = sorted(syl_to_han_ids.keys())
    syl2id = {s: i + 1 for i, s in enumerate(syl_list)}  # 0 = fallback (all True)
    syl_mask_table = torch.zeros((len(syl_list) + 1, len(han_chars)), dtype=torch.bool, device=device)
    syl_mask_table[0] = True
    for s, sid in syl2id.items():
        syl_mask_table[sid, syl_to_han_ids[s]] = True
    print(f"[M2-v0.5.1] device={device} base={args.base_model} simplified_han={len(han_chars)} syls={len(syl_to_han_ids)}", flush=True)

    train_recs = list(iter_replay_jsonl(args.train_jsonl))
    dev_recs = list(iter_replay_jsonl(args.dev_jsonl))
    blind_recs = list(iter_replay_jsonl(args.blind_jsonl)) if args.blind_jsonl and args.blind_jsonl.is_file() else []

    model = MiniRbtMaskedScorer(args.base_model, han_tok_ids).to(device)
    teacher = None
    teacher_han_ids = None
    if args.macbert_teacher and args.distill_alpha > 0:
        t_tok = AutoTokenizer.from_pretrained(args.macbert_teacher)
        t_vocab = t_tok.get_vocab()
        unk_t = t_vocab.get("[UNK]", 100)
        teacher_han_ids = torch.tensor([t_vocab.get(ch, unk_t) for ch in han_chars], dtype=torch.long, device=device)
        teacher = AutoModelForMaskedLM.from_pretrained(args.macbert_teacher).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[M2-v0.5.1] MacBERT teacher loaded: {args.macbert_teacher}", flush=True)

    # 先测 zero-shot MiniRBT 基线，验证预训练 MLM 头开局能力
    zs = evaluate_m2_mlm(model, dev_recs[:500], tok_vocab, han_chars, han2id, syl_to_han_ids, args.max_len, device, "real")
    print(f"[M2-v0.5.1] zero-shot MiniRBT dev500={zs}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(2026)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pad_id = tok_vocab.get("[PAD]", 0)
    mask_id = tok_vocab.get("[MASK]", 103)
    best_acc = -1.0

    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_recs)
        samples = []
        for r in train_recs:
            s = encode_mlm_sample(r, tok_vocab, han_chars, han2id, syl_to_han_ids, args.max_len, ctx_mode="augment", rng=rng)
            if s is not None:
                samples.append(s)

        loss_sum = 0.0
        steps = 0
        for i in range(0, len(samples), args.batch_size):
            batch = samples[i : i + args.batch_size]
            if not batch:
                continue
            b_len = max(len(x["input_ids"]) for x in batch)
            inp = torch.tensor(
                [x["input_ids"] + [pad_id] * (b_len - len(x["input_ids"])) for x in batch],
                dtype=torch.long,
                device=device,
            )
            msk = torch.tensor(
                [[1.0] * len(x["input_ids"]) + [0.0] * (b_len - len(x["input_ids"])) for x in batch],
                dtype=torch.float32,
                device=device,
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(inp, msk)  # [B, T, num_han]

                # 1. 向量化同音字集合内掩码 CE（主损失，错字位 2.0× 加权）+ 0.25 全字表 CE
                b_list, p_list, g_list, s_list, w_list = [], [], [], [], []
                for b_idx, item in enumerate(batch):
                    for offset, (g_hid, syl, is_e) in enumerate(zip(item["gold_han_ids"], item["syllables"], item["is_err"])):
                        b_list.append(b_idx)
                        p_list.append(item["st"] + offset)
                        g_list.append(g_hid)
                        sid = syl2id.get(syl, 0)
                        if sid != 0 and not bool(syl_mask_table[sid, g_hid].item()):
                            sid = 0
                        s_list.append(sid)
                        w_list.append(2.0 if is_e else 1.0)

                if not b_list:
                    continue
                b_t = torch.tensor(b_list, dtype=torch.long, device=device)
                p_t = torch.tensor(p_list, dtype=torch.long, device=device)
                g_t = torch.tensor(g_list, dtype=torch.long, device=device)
                s_t = torch.tensor(s_list, dtype=torch.long, device=device)
                w_t = torch.tensor(w_list, dtype=torch.float32, device=device)

                sel_logits = logits[b_t, p_t]  # [M, num_han]
                homo_logits = sel_logits.masked_fill(~syl_mask_table[s_t], -1e4)
                ce_homo = (F.cross_entropy(homo_logits, g_t, reduction="none") * w_t).mean()
                ce_full = (F.cross_entropy(sel_logits, g_t, reduction="none") * w_t).mean()
                loss = ce_homo + 0.25 * ce_full

                # 2. MacBERT-base 软分布蒸馏（每句随机取一个目标位，保持 [MASK] 对齐）
                if teacher is not None and teacher_han_ids is not None and args.distill_alpha > 0:
                    t_inp = inp.clone()
                    pos_list = []
                    for b_idx, item in enumerate(batch):
                        err_pos = [item["st"] + k for k, e in enumerate(item["is_err"]) if e]
                        p = rng.choice(err_pos) if err_pos else rng.randint(item["st"], item["ed"] - 1)
                        t_inp[b_idx, p] = mask_id
                        pos_list.append(p)
                    with torch.no_grad():
                        t_out = teacher(input_ids=t_inp, attention_mask=msk.long()).logits
                    b_ar = torch.arange(len(batch), device=device)
                    p_t = torch.tensor(pos_list, dtype=torch.long, device=device)
                    t_pos = t_out[b_ar, p_t][:, teacher_han_ids]
                    s_pos = logits[b_ar, p_t]
                    kl = F.kl_div(F.log_softmax(s_pos / 2.0, dim=-1), F.softmax(t_pos / 2.0, dim=-1), reduction="batchmean") * 4.0
                    loss = (1.0 - args.distill_alpha) * loss + args.distill_alpha * kl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            steps += 1

        dev_m = evaluate_m2_mlm(model, dev_recs, tok_vocab, han_chars, han2id, syl_to_han_ids, args.max_len, device, "real")
        print(f"[M2-v0.5.1] ep={ep}/{args.epochs} loss={loss_sum/max(1,steps):.4f} dev_real={dev_m}", flush=True)
        if dev_m["homophone_char_acc"] > best_acc:
            best_acc = dev_m["homophone_char_acc"]
            torch.save(model.state_dict(), args.out_dir / "best_m2_mlm.pt")

    model.load_state_dict(torch.load(args.out_dir / "best_m2_mlm.pt", map_location=device))
    dev_ablation = {
        mode: evaluate_m2_mlm(model, dev_recs, tok_vocab, han_chars, han2id, syl_to_han_ids, args.max_len, device, mode)
        for mode in ("real", "empty", "shuffled")
    }
    blind_ablation = (
        {mode: evaluate_m2_mlm(model, blind_recs, tok_vocab, han_chars, han2id, syl_to_han_ids, args.max_len, device, mode) for mode in ("real", "empty", "shuffled")}
        if blind_recs
        else {}
    )
    report = {
        "version": "v0.5.1",
        "zero_shot_dev500": zs,
        "dev": dev_ablation,
        "blind_test": blind_ablation,
    }
    (args.out_dir / "m2-mlm-eval-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[M2-v0.5.1-Eval] {json.dumps(report, ensure_ascii=False, indent=2)}", flush=True)

    # 三端导出：CPU 动态 INT8 + WebGPU 动态 FP16 + NPU 静态 1x32 FP32
    def dummy_fn(b: int, t: int):
        return (torch.ones((b, t), dtype=torch.long), torch.ones((b, t), dtype=torch.float32))

    export_meta = export_three_backends(
        model=model,
        out_dir=args.out_dir,
        stem="minirbt-mlm-m2",
        dummy_fn=dummy_fn,
        input_names=["input_ids", "attention_mask"],
        output_names=["han_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "han_logits": {0: "batch", 1: "seq_len"},
        },
        static_buckets=[(1, 32)],
        opset_version=14,
    )
    (args.out_dir / "han_vocab.txt").write_text("\n".join(han_chars) + "\n", encoding="utf-8")
    export_meta["base_model"] = args.base_model
    export_meta["macbert_teacher"] = args.macbert_teacher
    export_meta["version"] = "v0.5.1"
    export_meta["han_vocab_size"] = len(han_chars)
    export_meta["attention_mask_dtype"] = "float32"
    (args.out_dir / "m2-mlm-export-meta.json").write_text(json.dumps(export_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[M2-v0.5.1-Export] {json.dumps(export_meta, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
