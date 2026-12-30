#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M1 零微调锚点基线：直接用未微调的 hfl/chinese-electra-180g-small-discriminator
（ElectraForPreTraining 逐字 RTD）在 libfeelime 离线回放候选池上做纯重排评测。

严格按 Issue #1 补充回复口径输出三段漏斗指标：
- pool_coverage（正确答案进入候选池比例）
- rerank_hit_given_pool（进入候选池后排到首位比例）
- model_top1 / model_top5 / fixed / broken（原本正确却被改错句数）
并分别报告 real / empty / shuffled 三种前文模式。

用法：
  python3 pipelines/p1-context-lm/eval_electra_zeroshot.py \
    --model hfl/chinese-electra-180g-small-discriminator \
    --eval-jsonl work/m0-replayed/dev.jsonl \
    --max-candidates 24 \
    --out-json work/m1-out/electra-zeroshot-report.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, ElectraForPreTraining

from replay_schema import ReplayRecord, iter_replay_jsonl


def encode_cand_spans(
    tok_vocab: Dict[str, int],
    left_ctx: str,
    cand_text: str,
    right_ctx: str,
    max_len: int = 64,
) -> Tuple[List[int], List[int], int, int]:
    """逐字编码 `[CLS] + left + cand + right + [SEP]`（保留原输入词表 ID，无 [SEP] 割裂语义）。
    返回 `(input_ids, attention_mask, cand_start, cand_end)`。
    """
    cls_id = tok_vocab.get("[CLS]", 101)
    sep_id = tok_vocab.get("[SEP]", 102)
    unk_id = tok_vocab.get("[UNK]", 100)
    pad_id = tok_vocab.get("[PAD]", 0)

    def enc(s: str) -> List[int]:
        return [tok_vocab.get(ch, unk_id) for ch in s]

    l_ids = enc(left_ctx)
    c_ids = enc(cand_text)
    r_ids = enc(right_ctx)

    # 优先保留完整 candidate，按需裁剪左右文
    budget = max_len - 2 - len(c_ids)
    if budget < 0:
        c_ids = c_ids[: max_len - 2]
        l_ids, r_ids = [], []
    elif len(l_ids) + len(r_ids) > budget:
        r_keep = min(len(r_ids), max(0, budget // 3))
        l_keep = max(0, budget - r_keep)
        l_ids = l_ids[-l_keep:] if l_keep > 0 else []
        r_ids = r_ids[:r_keep]

    cand_start = 1 + len(l_ids)
    cand_end = cand_start + len(c_ids)
    ids = [cls_id] + l_ids + c_ids + r_ids + [sep_id]
    mask = [1] * len(ids)
    if len(ids) < max_len:
        pad_n = max_len - len(ids)
        ids += [pad_id] * pad_n
        mask += [0] * pad_n
    return ids, mask, cand_start, cand_end


@torch.no_grad()
def evaluate_zeroshot(
    model: ElectraForPreTraining,
    tok_vocab: Dict[str, int],
    records: List[ReplayRecord],
    max_candidates: int,
    max_len: int,
    freq_weight: float,
    ctx_mode: str,
    device: torch.device,
) -> dict:
    model.eval()
    total = len(records)
    base_top1 = top1 = top5 = fixed = broken = in_pool_cnt = 0
    t0 = time.perf_counter()

    for rec in records:
        if not rec.candidates:
            continue
        cands = rec.candidates[:max_candidates]
        base_ok = cands[0].text == rec.gold_text
        if base_ok:
            base_top1 += 1

        gold_idx = -1
        for i, c in enumerate(cands):
            if c.text == rec.gold_text:
                gold_idx = i
                break
        if gold_idx >= 0:
            in_pool_cnt += 1

        left, right = rec.left_ctx, rec.right_ctx
        if ctx_mode == "empty":
            left, right = "", ""
        elif ctx_mode == "shuffled":
            chars = list(left)
            random.Random(hash(rec.id)).shuffle(chars)
            left = "".join(chars)

        id_rows, mask_rows, spans = [], [], []
        for c in cands:
            ids, mask, st, ed = encode_cand_spans(tok_vocab, left, c.text, right, max_len=max_len)
            id_rows.append(ids)
            mask_rows.append(mask)
            spans.append((st, ed))

        inp = torch.tensor(id_rows, dtype=torch.long, device=device)
        msk = torch.tensor(mask_rows, dtype=torch.long, device=device)
        # ElectraForPreTraining 输出每个位置的被替换 logit（越大表示越疑似错字）
        rtd_logits = model(input_ids=inp, attention_mask=msk).logits  # [K, T]
        rtd_probs = torch.sigmoid(rtd_logits).cpu().numpy()

        freqs = [c.freq_score for c in cands]
        f_max = max(freqs)
        f_std = float(np.std(freqs) + 1e-5) if len(freqs) > 1 else 1.0

        scores = []
        for i, (st, ed) in enumerate(spans):
            seg = rtd_probs[i, st:ed]
            # 负的异常分：sum + max 同时压制单字明显错别字与多字生硬组合
            rtd_penalty = float(seg.sum() + seg.max()) if seg.size > 0 else 0.0
            norm_freq = (cands[i].freq_score - f_max) / f_std
            scores.append(-rtd_penalty + freq_weight * norm_freq - 0.5 * cands[i].spell_cost)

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

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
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
        "avg_ms_per_query": round(elapsed_ms / max(1, total), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shot ELECTRA-small RTD reranker baseline")
    ap.add_argument("--model", type=str, default="hfl/chinese-electra-180g-small-discriminator")
    ap.add_argument("--eval-jsonl", type=Path, required=True)
    ap.add_argument("--max-candidates", type=int, default=24)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--freq-weight", type=float, default=0.25)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    vocab = tok.get_vocab()
    model = ElectraForPreTraining.from_pretrained(args.model).to(device)
    records = list(iter_replay_jsonl(args.eval_jsonl))

    report = {
        "model": args.model,
        "max_candidates": args.max_candidates,
        "freq_weight": args.freq_weight,
        "results": {
            mode: evaluate_zeroshot(
                model, vocab, records, args.max_candidates, args.max_len, args.freq_weight, mode, device
            )
            for mode in ("real", "empty", "shuffled")
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
