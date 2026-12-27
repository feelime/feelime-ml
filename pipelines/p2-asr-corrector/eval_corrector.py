#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2: 端侧同构评测脚本（验证 MiniRBT INT8 语音纠错的真实纠正率与正常句误改率）。

严格复刻 Android 端 `AsrCorrectorGuard` 的护栏口径：
  - 只允许单汉字等长替换，绝不修改数字/ASCII/标点
  - 新字概率 >= min_confidence (默认 0.85)
  - 相对原字概率优势 >= min_gain (默认 0.35)
  - 单句最多改 max_edits 处 (默认 3)

输出核心指标（同时报告 Raw Argmax 与 +Guard 端侧实测）：
  1. 正常句误改率（Clean False-Edit Rate，越低越好，目标 < 1%）
  2. 错字位置纠正率（Error Char Recall / Precision / F0.5）
  3. 含错句整句完全修复率（Exact Sentence Fix Rate）
  4. CPU 2 线程平均推理耗时（ms）
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF


def softmax_pair(row: np.ndarray, best_id: int, orig_id: int) -> Tuple[float, float]:
    m = float(np.max(row))
    exps = np.exp(row - m)
    s = float(np.sum(exps))
    return float(exps[best_id] / s), float(exps[orig_id] / s)


def apply_guard(
    original: str,
    proposals: List[Tuple[int, str, float, float]],
    min_conf: float,
    min_gain: float,
    max_edits: int,
) -> str:
    accepted = [
        p for p in proposals
        if 0 <= p[0] < len(original)
        and is_cjk(original[p[0]])
        and len(p[1]) == 1 and is_cjk(p[1])
        and p[1] != original[p[0]]
        and p[2] >= min_conf
        and p[3] >= min_gain
    ]
    accepted.sort(key=lambda x: -x[3])
    accepted = accepted[:max_edits]
    if not accepted:
        return original
    chars = list(original)
    for idx, rep, _, _ in accepted:
        chars[idx] = rep
    return "".join(chars)


def load_vocab(path: Path) -> Tuple[List[str], Dict[str, int]]:
    id2tok = [line.rstrip("\r\n") for line in open(path, encoding="utf-8")]
    tok2id = {t: i for i, t in enumerate(id2tok)}
    return id2tok, tok2id


def evaluate_model(
    model_path: Path,
    vocab_path: Path,
    eval_rows: List[dict],
    guard_configs: List[Tuple[str, float, float, int]],
) -> dict:
    id2tok, tok2id = load_vocab(vocab_path)
    cls_id = tok2id.get("[CLS]", 101)
    sep_id = tok2id.get("[SEP]", 102)
    unk_id = tok2id.get("[UNK]", 100)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    # 先跑一遍推理收集每句的候选修改提议，便于同时扫描多组 Guard 阈值
    cached_proposals = []
    latencies_ms = []
    for row in eval_rows:
        src = row["src"]
        if len(src) > 60:
            src = src[:60]
        ids = [cls_id] + [tok2id.get(ch, unk_id) for ch in src] + [sep_id]
        mask = [1] * len(ids)
        inp_ids = np.array([ids], dtype=np.int64)
        inp_mask = np.array([mask], dtype=np.int64)

        t0 = time.perf_counter()
        logits = sess.run(["logits"], {"input_ids": inp_ids, "attention_mask": inp_mask})[0][0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        props = []
        for i, ch in enumerate(src):
            if not is_cjk(ch):
                continue
            orig_id = ids[i + 1]
            if orig_id == unk_id:
                continue
            lrow = logits[i + 1]
            best_id = int(np.argmax(lrow))
            if best_id == orig_id or best_id >= len(id2tok):
                continue
            tok = id2tok[best_id]
            if len(tok) != 1:
                continue
            p_best, p_orig = softmax_pair(lrow, best_id, orig_id)
            props.append((i, tok, p_best, p_best - p_orig))
        cached_proposals.append(props)

    results = {}
    for name, min_conf, min_gain, max_edits in guard_configs:
        clean_total = clean_false_edited = 0
        err_sent_total = err_sent_exact = 0
        tp = fp = fn = 0

        for row, props in zip(eval_rows, cached_proposals):
            src = row["src"][:60]
            tgt = row["tgt"][:len(src)]
            pred = apply_guard(src, props, min_conf, min_gain, max_edits)

            if src == tgt:
                clean_total += 1
                if pred != src:
                    clean_false_edited += 1
            else:
                err_sent_total += 1
                if pred == tgt:
                    err_sent_exact += 1

            for s_ch, t_ch, p_ch in zip(src, tgt, pred):
                if s_ch != t_ch:
                    if p_ch == t_ch:
                        tp += 1
                    else:
                        fn += 1
                        if p_ch != s_ch:
                            fp += 1
                else:
                    if p_ch != s_ch:
                        fp += 1

        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f05 = (1.25 * prec * rec) / (0.25 * prec + rec) if (prec + rec) else 0.0
        results[name] = {
            "min_conf": min_conf,
            "min_gain": min_gain,
            "max_edits": max_edits,
            "clean_total": clean_total,
            "clean_false_edited": clean_false_edited,
            "clean_false_edit_rate": round(clean_false_edited / max(1, clean_total), 4),
            "err_sent_total": err_sent_total,
            "err_sent_exact_fix_rate": round(err_sent_exact / max(1, err_sent_total), 4),
            "char_tp": tp,
            "char_fp": fp,
            "char_fn": fn,
            "char_precision": round(prec, 4),
            "char_recall": round(rec, 4),
            "char_f05": round(f05, 4),
        }

    return {
        "model": str(model_path.name),
        "samples": len(eval_rows),
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "configs": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate P2 INT8 ONNX ASR Corrector with AsrCorrectorGuard")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--eval-jsonl", type=Path, required=True)
    ap.add_argument("--max-samples", type=int, default=1000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.eval_jsonl, encoding="utf-8")][: args.max_samples]
    configs = [
        ("raw_argmax", 0.0, 0.0, 64),
        ("guard_0.80_0.30", 0.80, 0.30, 3),
        ("guard_default_0.85_0.35", 0.85, 0.35, 3),
        ("guard_strict_0.92_0.50", 0.92, 0.50, 3),
        ("guard_ultra_0.96_0.70", 0.96, 0.70, 3),
    ]
    report = evaluate_model(args.model, args.vocab, rows, configs)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
