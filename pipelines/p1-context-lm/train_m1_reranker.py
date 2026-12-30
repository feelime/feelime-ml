#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M1 路线 A：基于 ELECTRA-small 逐字 RTD 信号的轻量候选判别器训练与 INT8 导出。

严格对齐 Issue #1 补充回复约定：
- 保留原输入词表 ID（直接加载 `hfl/chinese-electra-180g-small-discriminator`）；
- 用候选区间内的逐字 RTD 聚合分（sum / mean / max）融合 `libfeelime` 词频分与拼写代价；
- 保留 `top1_ok` 样本并施加防退化加权（`--anti-regress-weight`）；
- 训练期上下文鲁棒增强：30% 丢左文 / 15% 打乱左文 / 50% 丢右文；
- 评测统一输出三段漏斗指标：`pool_coverage`、`rerank_hit_given_pool`、`model_top1`、`fixed`、`broken`；
- 导出 ONNX 并对 `MatMul / Gemm / Gather` 执行按通道动态 INT8 量化（~14 MiB）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from eval_electra_zeroshot import encode_cand_spans
from model_context import ElectraRtdReranker
from replay_schema import ReplayRecord, iter_replay_jsonl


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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, List[float] | None]:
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

    freqs = [c.freq_score for c in cands]
    f_max = max(freqs) if freqs else 0.0
    f_std = float(np.std(freqs) + 1e-5) if len(freqs) > 1 else 1.0

    id_rows, mask_rows, cmask_rows, prior_rows = [], [], [], []
    teacher_scores: List[float] = []
    has_teacher = all(c.teacher_score is not None for c in cands)
    for c in cands:
        ids, mask, st, ed = encode_cand_spans(vocab, left, c.text, right, max_len=max_len)
        cmask = [0.0] * max_len
        for p in range(st, min(ed, max_len)):
            cmask[p] = 1.0
        id_rows.append(ids)
        mask_rows.append(mask)
        cmask_rows.append(cmask)
        prior_rows.append([(c.freq_score - f_max) / f_std, float(c.spell_cost)])
        if has_teacher:
            teacher_scores.append(float(c.teacher_score))  # type: ignore

    return (
        torch.tensor(id_rows, dtype=torch.long, device=device),
        torch.tensor(mask_rows, dtype=torch.long, device=device),
        torch.tensor(cmask_rows, dtype=torch.float32, device=device),
        torch.tensor(prior_rows, dtype=torch.float32, device=device),
        gold_idx,
        teacher_scores if has_teacher else None,
    )


@torch.no_grad()
def evaluate_split(
    model: ElectraRtdReranker,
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
        inp, mask, cmask, prior, gold_idx, _ = prepare_group_tensors(
            rec, vocab, max_cands, max_len, device, ctx_mode=ctx_mode
        )
        if gold_idx >= 0:
            in_pool_cnt += 1
        scores = model(inp, mask, cmask, prior).cpu().tolist()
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
        "rerank_hit_given_pool": round(top1 / max(1, in_pool_cnt), 4),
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
    ap = argparse.ArgumentParser(description="Train M1 ELECTRA-small RTD Reranker on libfeelime replay JSONL")
    ap.add_argument("--base-model", type=str, default="hfl/chinese-electra-180g-small-discriminator")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--dev-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-candidates", type=int, default=24)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--anti-regress-weight", type=float, default=1.5)
    ap.add_argument("--distill-alpha", type=float, default=0.0)
    ap.add_argument("--grad-accum", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.base_model)
    vocab = tok.get_vocab()
    train_recs = [r for r in iter_replay_jsonl(args.train_jsonl) if r.bucket in ("top1_ok", "in_pool")]
    dev_recs = list(iter_replay_jsonl(args.dev_jsonl))
    print(f"[M1-RTD] device={device} vocab={len(vocab)} train_supervised={len(train_recs)} dev_all={len(dev_recs)}", flush=True)

    model = ElectraRtdReranker(args.base_model).to(device)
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
        for rec in train_recs:
            inp, mask, cmask, prior, gold_idx, t_scores = prepare_group_tensors(
                rec, vocab, args.max_candidates, args.max_len, device, ctx_mode="augment", rng=rng
            )
            if gold_idx < 0 or inp.shape[0] < 2:
                continue
            scores = model(inp, mask, cmask, prior)
            ce = F.cross_entropy(scores.unsqueeze(0), torch.tensor([gold_idx], device=device))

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
        print(f"[M1-RTD] ep={ep} train_loss={loss_sum/max(1,steps):.4f} dev_real={real_m}", flush=True)
        if real_m["model_top1"] > best_top1:
            best_top1 = real_m["model_top1"]
            torch.save(model.state_dict(), args.out_dir / "best_m1_rtd.pt")

    model.load_state_dict(torch.load(args.out_dir / "best_m1_rtd.pt", map_location=device))
    ablation = {
        mode: evaluate_split(model, dev_recs, vocab, args.max_candidates, args.max_len, device, mode)
        for mode in ("real", "empty", "shuffled")
    }
    (args.out_dir / "m1-rtd-eval-report.json").write_text(
        json.dumps(ablation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[M1-RTD-Eval] {json.dumps(ablation, ensure_ascii=False, indent=2)}", flush=True)

    # 导出 ONNX 并对 MatMul + Gemm + Gather 执行按通道动态 INT8 量化（保留原输入词表 ID）
    model.cpu().eval()
    fp32_path = args.out_dir / "electra-rtd-m1.fp32.onnx"
    int8_path = args.out_dir / "electra-rtd-m1.int8.onnx"
    dummy_ids = torch.ones((args.max_candidates, args.max_len), dtype=torch.long)
    dummy_mask = torch.ones((args.max_candidates, args.max_len), dtype=torch.long)
    dummy_cmask = torch.zeros((args.max_candidates, args.max_len), dtype=torch.float32)
    dummy_cmask[:, 1:5] = 1.0
    dummy_prior = torch.zeros((args.max_candidates, 2), dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask, dummy_cmask, dummy_prior),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "cand_mask", "prior_feats"],
        output_names=["scores"],
        dynamic_axes={
            "input_ids": {0: "batch"},
            "attention_mask": {0: "batch"},
            "cand_mask": {0: "batch"},
            "prior_feats": {0: "batch"},
            "scores": {0: "batch"},
        },
        opset_version=14,
        do_constant_folding=True,
    )
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )
    id2tok = [None] * len(tok)
    for t, i in vocab.items():
        if 0 <= i < len(id2tok):
            id2tok[i] = t
    (args.out_dir / "context.vocab").write_text("\n".join(t or "[UNK]" for t in id2tok) + "\n", encoding="utf-8")

    meta = {
        "base_model": args.base_model,
        "model": int8_path.name,
        "bytes": int8_path.stat().st_size,
        "mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(int8_path),
        "max_len": args.max_len,
        "max_candidates": args.max_candidates,
        "quant_ops": ["MatMul", "Gemm", "Gather"],
        "per_channel": True,
    }
    (args.out_dir / "m1-rtd-export-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[M1-RTD-Export] {meta}", flush=True)


if __name__ == "__main__":
    main()
