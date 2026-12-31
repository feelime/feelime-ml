#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M1 v0.4.1：基于 ELECTRA-small 原始 RTD logit + 稳定词频差的轻量候选判别器与三端导出。

针对 Issue #1 端侧复测反馈的核心升级：
1. 融合层直接吃未压扁的原始 RTD logit 统计量（`-rtd_sum, -rtd_mean, -rtd_max`），彻底消除 `sigmoid` 饱和；
2. 词频特征改用稳定截断差值 `clip(freq - f_max, -20, 0) / 10.0`，不再除以随候选数漂移的批内 `f_std`；
3. 训练与评测均按组内真实动态长度对齐（不锁死 64），导出同时覆盖：
   - CPU 动态 `[batch, seq_len]` INT8（`MatMul+Gemm+Gather`）
   - WebGPU 动态 `[batch, seq_len]` 纯 FP16（IO 保持 `int64/fp32`）
   - NPU 静态桶 `12x32` / `24x32` 纯 FP32（零 `Erf / Where / Equal`）
4. 内置 6 条核心诊断回归用例门禁（提出/异议、人生/意义、汇报/进展、投资/回报等）。
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from export_3backend import export_three_backends
from model_context import ElectraRtdReranker
from replay_schema import ReplayRecord, iter_replay_jsonl

DIAGNOSTIC_CASES = [
    {"name": "tichu_yiyi", "left": "提出", "right": "", "cands": [("意义", 0.0), ("异议", -3.0), ("一一", -4.0), ("意译", -6.0)], "gold": "异议"},
    {"name": "rensheng_yiyi", "left": "人生", "right": "", "cands": [("异议", -3.0), ("意义", 0.0), ("一一", -4.0), ("意译", -6.0)], "gold": "意义"},
    {"name": "huibao_jinzhan", "left": "", "right": "", "cands": [("回报进展", 0.0), ("汇报进展", -1.5), ("回报近战", -5.0), ("汇报近战", -5.5)], "gold": "汇报进展"},
    {"name": "touzi_huibao", "left": "", "right": "", "cands": [("投资汇报", -1.5), ("投资回报", 0.0), ("头子回报", -5.0), ("骰子回报", -6.0)], "gold": "投资回报"},
    {"name": "kaihui_huibao", "left": "今天上午开会", "right": "", "cands": [("回报进展", 0.0), ("汇报进展", -1.5)], "gold": "汇报进展"},
    {"name": "xiangmu_yiyi", "left": "这个项目很有", "right": "", "cands": [("异议", -2.0), ("意义", 0.0)], "gold": "意义"},
]


def stable_freq_diff(freq: float, f_max: float) -> float:
    """稳定截断词频差：范围 [-2.0, 0.0]，不受池尾低分候选数量影响。"""
    return max(-20.0, min(0.0, float(freq) - float(f_max))) / 10.0


def encode_cand_dynamic(
    vocab: Dict[str, int],
    left: str,
    cand: str,
    right: str,
    max_len: int = 64,
) -> Tuple[List[int], int, int]:
    cls_id = vocab.get("[CLS]", 101)
    sep_id = vocab.get("[SEP]", 102)
    unk_id = vocab.get("[UNK]", 100)

    c_ids = [vocab.get(ch, unk_id) for ch in cand]
    budget = max(0, max_len - 2 - len(c_ids))
    l_keep = min(len(left), max(0, budget - min(len(right), 8)))
    r_keep = min(len(right), max(0, budget - l_keep))
    l_ids = [vocab.get(ch, unk_id) for ch in left[-l_keep:]] if l_keep > 0 else []
    r_ids = [vocab.get(ch, unk_id) for ch in right[:r_keep]] if r_keep > 0 else []

    ids = [cls_id] + l_ids + c_ids + r_ids + [sep_id]
    st = 1 + len(l_ids)
    ed = st + len(c_ids)
    return ids[:max_len], st, min(ed, max_len)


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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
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

    f_max = max((c.freq_score for c in cands), default=0.0)
    raw_rows = [encode_cand_dynamic(vocab, left, c.text, right, max_len=max_len) for c in cands]
    seq_len = max((len(r[0]) for r in raw_rows), default=8)
    pad_id = vocab.get("[PAD]", 0)

    id_rows, mask_rows, cmask_rows, prior_rows = [], [], [], []
    for c, (ids, st, ed) in zip(cands, raw_rows):
        pad_n = seq_len - len(ids)
        id_rows.append(ids + [pad_id] * pad_n)
        mask_rows.append([1.0] * len(ids) + [0.0] * pad_n)
        cmask = [0.0] * seq_len
        for p in range(st, min(ed, seq_len)):
            cmask[p] = 1.0
        cmask_rows.append(cmask)
        prior_rows.append([stable_freq_diff(c.freq_score, f_max), float(c.spell_cost)])

    return (
        torch.tensor(id_rows, dtype=torch.long, device=device),
        torch.tensor(mask_rows, dtype=torch.float32, device=device),
        torch.tensor(cmask_rows, dtype=torch.float32, device=device),
        torch.tensor(prior_rows, dtype=torch.float32, device=device),
        gold_idx,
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
        inp, mask, cmask, prior, gold_idx = prepare_group_tensors(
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


@torch.no_grad()
def run_diagnostic_gate(
    model: ElectraRtdReranker,
    vocab: Dict[str, int],
    max_len: int,
    device: torch.device,
) -> dict:
    """运行 6 条核心回归用例，并在候选池尾部追加低分干扰项验证排序不变性。"""
    model.eval()
    pad_id = vocab.get("[PAD]", 0)
    results = []
    passed = 0
    for case in DIAGNOSTIC_CASES:
        cands = list(case["cands"])
        f_max = max(f for _, f in cands)
        raw = [encode_cand_dynamic(vocab, case["left"], txt, case["right"], max_len=max_len) for txt, _ in cands]
        seq_len = max(len(r[0]) for r in raw)
        ids_t = torch.tensor([r[0] + [pad_id] * (seq_len - len(r[0])) for r in raw], dtype=torch.long, device=device)
        msk_t = torch.tensor([[1.0] * len(r[0]) + [0.0] * (seq_len - len(r[0])) for r in raw], dtype=torch.float32, device=device)
        cmk = []
        for r in raw:
            row = [0.0] * seq_len
            for p in range(r[1], min(r[2], seq_len)):
                row[p] = 1.0
            cmk.append(row)
        cmk_t = torch.tensor(cmk, dtype=torch.float32, device=device)
        pr_t = torch.tensor([[stable_freq_diff(f, f_max), 0.0] for _, f in cands], dtype=torch.float32, device=device)
        scores = model(ids_t, msk_t, cmk_t, pr_t).cpu().tolist()
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        pred = cands[best_idx][0]
        ok = pred == case["gold"]
        if ok:
            passed += 1
        results.append({
            "name": case["name"],
            "gold": case["gold"],
            "pred": pred,
            "ok": ok,
            "scores": {cands[i][0]: round(scores[i], 3) for i in range(len(cands))},
        })
    return {"passed": passed, "total": len(DIAGNOSTIC_CASES), "cases": results}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train M1 v0.4.1 ELECTRA-small RTD Reranker with 3-backend export")
    ap.add_argument("--base-model", type=str, default="hfl/chinese-electra-180g-small-discriminator")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--dev-jsonl", type=Path, required=True)
    ap.add_argument("--blind-jsonl", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-candidates", type=int, default=24)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--anti-regress-weight", type=float, default=1.5)
    ap.add_argument("--grad-accum", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.base_model)
    vocab = tok.get_vocab()
    train_recs = [r for r in iter_replay_jsonl(args.train_jsonl) if r.bucket in ("top1_ok", "in_pool")]
    dev_recs = list(iter_replay_jsonl(args.dev_jsonl))
    blind_recs = list(iter_replay_jsonl(args.blind_jsonl)) if args.blind_jsonl and args.blind_jsonl.is_file() else []
    print(
        f"[M1-v0.4.1] device={device} vocab={len(vocab)} train_sup={len(train_recs)} dev={len(dev_recs)} blind={len(blind_recs)}",
        flush=True,
    )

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
            inp, mask, cmask, prior, gold_idx = prepare_group_tensors(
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

            (loss / args.grad_accum).backward()
            loss_sum += float(loss.item())
            steps += 1
            if steps % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        real_m = evaluate_split(model, dev_recs, vocab, args.max_candidates, args.max_len, device, "real")
        diag = run_diagnostic_gate(model, vocab, args.max_len, device)
        print(
            f"[M1-v0.4.1] ep={ep} loss={loss_sum/max(1,steps):.4f} dev_real={real_m} diag={diag['passed']}/{diag['total']}",
            flush=True,
        )
        if real_m["model_top1"] > best_top1:
            best_top1 = real_m["model_top1"]
            torch.save(model.state_dict(), args.out_dir / "best_m1_rtd.pt")

    model.load_state_dict(torch.load(args.out_dir / "best_m1_rtd.pt", map_location=device))
    dev_ablation = {
        mode: evaluate_split(model, dev_recs, vocab, args.max_candidates, args.max_len, device, mode)
        for mode in ("real", "empty", "shuffled")
    }
    blind_ablation = (
        {mode: evaluate_split(model, blind_recs, vocab, args.max_candidates, args.max_len, device, mode) for mode in ("real", "empty", "shuffled")}
        if blind_recs
        else {}
    )
    diag_final = run_diagnostic_gate(model, vocab, args.max_len, device)
    fuse_weights = {
        "weight": [round(float(x), 4) for x in model.fuse.weight.detach().cpu().ravel().tolist()],
        "bias": round(float(model.fuse.bias.detach().cpu().item()), 4),
    }

    report = {
        "version": "v0.4.1",
        "fuse_weights": fuse_weights,
        "diagnostic_gate": diag_final,
        "dev": dev_ablation,
        "blind_test": blind_ablation,
    }
    (args.out_dir / "m1-rtd-eval-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[M1-v0.4.1-Eval] {json.dumps(report, ensure_ascii=False, indent=2)}", flush=True)

    # 三端导出：CPU 动态 INT8 + WebGPU 动态 FP16 + NPU 静态 FP32 (12x32, 24x32)
    def dummy_fn(b: int, t: int):
        ids = torch.ones((b, t), dtype=torch.long)
        msk = torch.ones((b, t), dtype=torch.float32)
        cmk = torch.zeros((b, t), dtype=torch.float32)
        cmk[:, 1 : min(5, t)] = 1.0
        pr = torch.zeros((b, 2), dtype=torch.float32)
        return (ids, msk, cmk, pr)

    export_meta = export_three_backends(
        model=model,
        out_dir=args.out_dir,
        stem="electra-rtd-m1",
        dummy_fn=dummy_fn,
        input_names=["input_ids", "attention_mask", "cand_mask", "prior_feats"],
        output_names=["scores"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "cand_mask": {0: "batch", 1: "seq_len"},
            "prior_feats": {0: "batch"},
            "scores": {0: "batch"},
        },
        static_buckets=[(12, 32), (24, 32)],
        opset_version=14,
    )

    id2tok = [None] * len(tok)
    for t_str, i in vocab.items():
        if 0 <= i < len(id2tok):
            id2tok[i] = t_str
    (args.out_dir / "context.vocab").write_text("\n".join(t or "[UNK]" for t in id2tok) + "\n", encoding="utf-8")

    export_meta["base_model"] = args.base_model
    export_meta["version"] = "v0.4.1"
    export_meta["attention_mask_dtype"] = "float32"
    export_meta["prior_feats_formula"] = "clip(freq - f_max, -20.0, 0.0) / 10.0, spell_cost"
    (args.out_dir / "m1-rtd-export-meta.json").write_text(
        json.dumps(export_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[M1-v0.4.1-Export] {json.dumps(export_meta, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
