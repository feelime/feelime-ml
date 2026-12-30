#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M2 + M3 一键执行脚本（在已完成 M0 回放的 Colab GPU 环境中运行）：
1. 训练 M2 路线 B 单塔双头模型（ELECTRA-small + 7,322 汉字 NAR 头 + MacBERT-base 蒸馏）
2. 在独立盲测集 blind_test.jsonl 上跑三态前文（real / empty / shuffled）验收
3. 核对 FP32 vs INT8 量化漂移与固定长度桶（16/32/48/64）CPU 2 线程延迟
4. 打包 /content/feelime-m2-dist.zip
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from replay_schema import iter_replay_jsonl
from train_m2_joint import (
    JointPinyinContextModel,
    build_han_and_syllable_tables,
    evaluate_m2,
    prepare_nar_sample,
)


def sh(cmd: str) -> None:
    print(f">>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def main() -> None:
    work = Path("/content/work-m0-m1")
    table_path = work / "feelime-main/scripts/data/luna_pinyin.table.txt"
    out_dir = work / "m2-out"

    sh(
        f"PYTHONUNBUFFERED=1 python3 {SCRIPT_DIR / 'train_m2_joint.py'} "
        "--base-model hfl/chinese-electra-180g-small-discriminator "
        "--macbert-teacher hfl/chinese-macbert-base "
        f"--table {table_path} "
        f"--train-jsonl {work / 'm0-replayed/train.jsonl'} "
        f"--dev-jsonl {work / 'm0-replayed/dev.jsonl'} "
        f"--out-dir {out_dir} "
        "--max-han 7322 --max-len 64 --batch-size 64 --epochs 3 --distill-alpha 0.3"
    )

    # M3: independent blind_test eval
    tok_vocab = AutoTokenizer.from_pretrained("hfl/chinese-electra-180g-small-discriminator").get_vocab()
    han_list, han2id, syl_list, syl2id, syl_to_han = build_han_and_syllable_tables(table_path, 7322)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = JointPinyinContextModel("hfl/chinese-electra-180g-small-discriminator", len(han_list), len(syl_list)).to(device)
    model.load_state_dict(torch.load(out_dir / "best_m2.pt", map_location=device))

    blind_recs = list(iter_replay_jsonl(work / "m0-replayed/blind_test.jsonl"))
    blind_report = {
        mode: evaluate_m2(model, blind_recs, tok_vocab, han_list, han2id, syl2id, syl_to_han, 64, device, mode)
        for mode in ("real", "empty", "shuffled")
    }
    (out_dir / "m3-blind-test-report.json").write_text(
        json.dumps(blind_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("[M3-BlindTest]", json.dumps(blind_report, ensure_ascii=False, indent=2), flush=True)

    # M3: FP32 vs INT8 quantization drift + fixed-length bucket latency
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    s_fp32 = ort.InferenceSession(str(out_dir / "joint-pinyin-m2.fp32.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    s_int8 = ort.InferenceSession(str(out_dir / "joint-pinyin-m2.int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    agree = total_pos = 0
    for rec in blind_recs[:200]:
        smp = prepare_nar_sample(rec, tok_vocab, han2id, syl2id, 64, "real")
        if not smp:
            continue
        feed = {
            "input_ids": np.array([smp["ids"]], dtype=np.int64),
            "attention_mask": np.array([smp["mask"]], dtype=np.int64),
            "syllable_ids": np.array([smp["syl_ids"]], dtype=np.int64),
        }
        h32 = s_fp32.run(["han_logits"], feed)[0][0]
        h8 = s_int8.run(["han_logits"], feed)[0][0]
        for p in range(smp["st"], smp["ed"]):
            total_pos += 1
            if int(np.argmax(h32[p])) == int(np.argmax(h8[p])):
                agree += 1

    bucket_ms = {}
    for slen in (16, 32, 48, 64):
        feed = {
            "input_ids": np.ones((1, 64), dtype=np.int64),
            "attention_mask": np.array([[1] * slen + [0] * (64 - slen)], dtype=np.int64),
            "syllable_ids": np.zeros((1, 64), dtype=np.int64),
        }
        for _ in range(3):
            s_int8.run(["han_logits", "rtd_logits"], feed)
        t0 = time.perf_counter()
        for _ in range(25):
            s_int8.run(["han_logits", "rtd_logits"], feed)
        bucket_ms[f"seq_{slen}"] = round((time.perf_counter() - t0) * 1000.0 / 25.0, 2)

    drift_report = {
        "fp32_vs_int8_top1_char_agreement": round(agree / max(1, total_pos), 4),
        "checked_positions": total_pos,
        "fp32_mb": round((out_dir / "joint-pinyin-m2.fp32.onnx").stat().st_size / (1024 * 1024), 2),
        "int8_mb": round((out_dir / "joint-pinyin-m2.int8.onnx").stat().st_size / (1024 * 1024), 2),
        "cpu_2thread_bucket_ms": bucket_ms,
    }
    (out_dir / "m3-quant-drift-report.json").write_text(
        json.dumps(drift_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("[M3-Drift]", json.dumps(drift_report, ensure_ascii=False, indent=2), flush=True)

    sh(
        f"cd {out_dir} && zip -j /content/feelime-m2-dist.zip "
        "joint-pinyin-m2.int8.onnx han_vocab.txt syllables.txt "
        "m2-eval-report.json m2-export-meta.json "
        "m3-blind-test-report.json m3-quant-drift-report.json && ls -lh /content/feelime-m2-dist.zip"
    )
    print("[M2+M3 ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
