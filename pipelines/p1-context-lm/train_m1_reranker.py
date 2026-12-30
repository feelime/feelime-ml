#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M1 路线 A：在 Google Colab L4/A100 上训练词表裁剪后的单塔候选判别器。

对齐 Issue #1 的全部训练与评测纪律：
- 支持 Top-2 / Top-8 / Top-24 候选池消融（--max-candidates）；
- 保留原首选正确（top1_ok）样本，并对「把原首选改错」施加防退化权重（--anti-regress-weight）；
- 训练期上下文鲁棒增强：30% 丢弃左文、15% 打乱左文、50% 丢弃右文；
- 优先纯监督基线（ListNet CE + Hard-Negative Margin），可选叠加教师软分 KL 蒸馏；
- 评测报告同时输出：真实前文 / 空白前文 / 打乱前文对照，含 Top-1、Top-5、改对/改错与净收益；
- 按固定长度桶导出 ONNX（seq_len=64）并执行 INT8 动态量化。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_context import ContextReranker
from replay_schema import ReplayRecord, iter_replay_jsonl


def load_pruned_vocab(encoder_dir: Path) -> Dict[str, int]:
    tokens = [l.rstrip("\r\n") for l in open(encoder_dir / "vocab.txt", encoding="utf-8")]
    return {t: i for i, t in enumerate(tokens)}


def encode_pair(
    vocab: Dict[str, int],
    left_ctx: str,
    cand_text: str,
    right_ctx: str,
    max_len: int = 64,
) -> Tuple[List[int], List[int]]:
    cls_id = vocab.get("[CLS]", 2)
    sep_id = vocab.get("[SEP]", 3)
    unk_id = vocab.get("[UNK]", 1)
    pad_id = vocab.get("[PAD]", 0)

    def enc(s: str) -> List[int]:
        return [vocab.get(ch, unk_id) for ch in s]

    ids = [cls_id] + enc(left_ctx) + [sep_id] + enc(cand_text) + [sep_id] + enc(right_ctx) + [sep_id]
    if len(ids) > max_len:
        ids = ids[: max_len - 1] + [sep_id]
    mask = [1] * len(ids)
    if len(ids) < max_len:
        pad_n = max_len - len(ids)
        ids += [pad_id] * pad_n
        mask += [0] * pad_n
    return ids, mask


def augment_context(left: str, right: str, rng: random.Random) -> Tuple[str, str]:
    r = rng.random()
    if r < 0.30:
        left = ""
    elif r < 0.45 and len(left) >= 2:
        chars = list(left)
        rng.shuffle(chars)
        left = "".join(chars)
    if rng.random() < 0.50:
        right = ""
    return left, right


def prepare_group_tensors(
    rec: ReplayRecord,
    vocab: Dict[str, int],
    max_cands: int,
    max_len: int,
    device: torch.device,
    ctx_mode: str = "real",
    rng: random.Random | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, List[float] | None]:
    left, right = rec.left_ctx, rec.right_ctx
    if ctx_mode == "augment" and rng is not None:
        left, right = augment_context(left, right, rng)
    elif ctx_mode == "empty":
        left, right = "", ""
    elif ctx_mode == "shuffled":
        chars = list(left)
        random.Random(hash(rec.id)).shuffle(chars)
        left = "".join(chars)

    cands = rec.candidates[:max_cands]
    gold_idx = -1
    for i, c in enumerate(cands):
        if c.text == rec.gold_text:
            gold_idx = i
            break

    # 组内标准化词频分
    freqs = [c.freq_score for c in cands]
    f_max = max(freqs) if freqs else 0.0
    f_std = (np.std(freqs) + 1e-5) if len(freqs) > 1 else 1.0

    id_rows, mask_rows, prior_rows = [], [], []
    teacher_scores: List[float] = []
    has_teacher = all(c.teacher_score is not None for c in cands)
    for c in cands:
        ids, mask = encode_pair(vocab, left, c.text, right, max_len=max_len)
        id_rows.append(ids)
        mask_rows.append(mask)
        prior_rows.append([(c.freq_score - f_max) / float(f_std), float(c.spell_cost)])
        if has_teacher:
            teacher_scores.append(float(c.teacher_score))  # type: ignore

    return (
        torch.tensor(id_rows, dtype=torch.long, device=device),
        torch.tensor(mask_rows, dtype=torch.long, device=device),
        torch.tensor(prior_rows, dtype=torch.float32, device=device),
        gold_idx,
        teacher_scores if has_teacher else None,
    )


@torch.no_grad()
def evaluate_split(
    model: ContextReranker,
    records: List[ReplayRecord],
    vocab: Dict[str, int],
    max_cands: int,
    max_len: int,
    device: torch.device,
    ctx_mode: str = "real",
) -> dict:
    model.eval()
    total = len(records)
    base_top1 = top1 = top5 = fixed = broken = in_pool_cnt = 0

    for rec in records:
        if not rec.candidates:
            continue
        base_ok = rec.candidates[0].text == rec.gold_text
        if base_ok:
            base_top1 += 1
        inp, mask, prior, gold_idx, _ = prepare_group_tensors(
            rec, vocab, max_cands, max_len, device, ctx_mode=ctx_mode
        )
        if gold_idx >= 0:
            in_pool_cnt += 1
        scores = model(inp, mask, prior).cpu().tolist()
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        pred_ok = order[0] == gold_idx
        if pred_ok:
            top1 += 1
        if gold_idx in order[:5]:
            top5 += 1
        if not base_ok and pred_ok:
            fixed += 1
        elif base_ok and not pred_ok:
            broken += 1

    return {
        "ctx_mode": ctx_mode,
        "total": total,
        "pool_coverage": round(in_pool_cnt / max(1, total), 4),
        "base_top1": round(base_top1 / max(1, total), 4),
        "model_top1": round(top1 / max(1, total), 4),
        "model_top5": round(top5 / max(1, total), 4),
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
    ap = argparse.ArgumentParser(description="Train M1 Route-A Context Reranker on libfeelime replay JSONL")
    ap.add_argument("--encoder-dir", type=Path, required=True, help="Output dir from prune_vocab.py")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--dev-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-candidates", type=int, default=12)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--anti-regress-weight", type=float, default=1.5)
    ap.add_argument("--distill-alpha", type=float, default=0.0, help=">0 时启用教师软分 KL 蒸馏")
    ap.add_argument("--grad-accum", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = load_pruned_vocab(args.encoder_dir)
    # 仅保留候选池中存在正确答案的样本用于判别器监督（oop 留给路线 B 生成训练）
    train_recs = [r for r in iter_replay_jsonl(args.train_jsonl) if r.bucket in ("top1_ok", "in_pool")]
    dev_recs = list(iter_replay_jsonl(args.dev_jsonl))
    print(f"[M1] device={device} vocab={len(vocab)} train_supervised={len(train_recs)} dev_all={len(dev_recs)}", flush=True)

    model = ContextReranker(str(args.encoder_dir)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(2026)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_top1 = -1.0

    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_recs)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        steps = 0
        for idx, rec in enumerate(train_recs, 1):
            inp, mask, prior, gold_idx, t_scores = prepare_group_tensors(
                rec, vocab, args.max_candidates, args.max_len, device, ctx_mode="augment", rng=rng
            )
            if gold_idx < 0 or inp.shape[0] < 2:
                continue
            scores = model(inp, mask, prior)
            ce = F.cross_entropy(scores.unsqueeze(0), torch.tensor([gold_idx], device=device))

            # 难负例 Margin 损失 + 原首选正确防退化加权
            neg_mask = torch.ones_like(scores, dtype=torch.bool)
            neg_mask[gold_idx] = False
            hard_neg = scores[neg_mask].max()
            margin_loss = F.relu(0.5 - (scores[gold_idx] - hard_neg))
            weight = args.anti_regress_weight if rec.bucket == "top1_ok" else 1.0
            loss = weight * (ce + 0.5 * margin_loss)

            if args.distill_alpha > 0 and t_scores is not None:
                t_prob = F.softmax(torch.tensor(t_scores, device=device), dim=-1)
                s_logp = F.log_softmax(scores, dim=-1)
                kl = F.kl_div(s_logp, t_prob, reduction="batchmean")
                loss = (1.0 - args.distill_alpha) * loss + args.distill_alpha * kl

            (loss / args.grad_accum).backward()
            loss_sum += float(loss.item())
            steps += 1
            if steps % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        real_m = evaluate_split(model, dev_recs, vocab, args.max_candidates, args.max_len, device, "real")
        print(f"[M1] ep={ep} train_loss={loss_sum/max(1,steps):.4f} dev_real={real_m}", flush=True)
        if real_m["model_top1"] > best_top1:
            best_top1 = real_m["model_top1"]
            torch.save(model.state_dict(), args.out_dir / "best_m1.pt")

    # 上下文消融报告（真实 / 空白 / 打乱前文）
    model.load_state_dict(torch.load(args.out_dir / "best_m1.pt", map_location=device))
    ablation = {
        mode: evaluate_split(model, dev_recs, vocab, args.max_candidates, args.max_len, device, mode)
        for mode in ("real", "empty", "shuffled")
    }
    (args.out_dir / "m1-eval-report.json").write_text(
        json.dumps(ablation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[M1-Eval] {json.dumps(ablation, ensure_ascii=False, indent=2)}", flush=True)

    # 固定长度桶导出 ONNX + INT8 动态量化
    model.cpu().eval()
    fp32_path = args.out_dir / "context-reranker-m1.fp32.onnx"
    int8_path = args.out_dir / "context-reranker-m1.int8.onnx"
    dummy_ids = torch.ones((args.max_candidates, args.max_len), dtype=torch.long)
    dummy_mask = torch.ones((args.max_candidates, args.max_len), dtype=torch.long)
    dummy_prior = torch.zeros((args.max_candidates, 2), dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask, dummy_prior),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "prior_feats"],
        output_names=["scores"],
        dynamic_axes={"input_ids": {0: "batch"}, "attention_mask": {0: "batch"}, "prior_feats": {0: "batch"}, "scores": {0: "batch"}},
        opset_version=14,
        do_constant_folding=True,
    )
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    meta = {
        "model": int8_path.name,
        "bytes": int8_path.stat().st_size,
        "mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(int8_path),
        "max_len": args.max_len,
        "max_candidates": args.max_candidates,
    }
    (args.out_dir / "m1-export-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[M1-Export] {meta}", flush=True)


if __name__ == "__main__":
    main()
