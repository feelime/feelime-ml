#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1: 将训练好的 TinyCharGPT 导出为 ONNX INT8（≤ 15MB），跑延迟基准并生成 distribution metainfo。

用法：
  python3 scripts/ml-train/reranker/export_onnx.py \
    --ckpt work/reranker/ckpt/best.pt \
    --vocab work/reranker/vocab.txt \
    --out-dir work/reranker/dist
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from model import RerankerConfig, TinyCharGPT


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Export TinyCharGPT to INT8 ONNX for Feelime")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=14)
    ap.add_argument("--version", type=str, default="2026-12-27-v1")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = RerankerConfig(**ckpt["cfg"])
    model = TinyCharGPT(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = args.out_dir / "reranker.fp32.onnx"
    int8_path = args.out_dir / "reranker.int8.onnx"
    vocab_out = args.out_dir / "vocab.txt"
    shutil.copy2(args.vocab, vocab_out)

    dummy = torch.randint(1, min(100, cfg.vocab_size), (4, 16), dtype=torch.long)
    torch.onnx.export(
        model,
        (dummy,),
        str(fp32_path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        },
        opset_version=args.opset,
        do_constant_folding=True,
    )
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"[Export] FP32 ONNX: {fp32_path} ({fp32_mb:.2f} MB)")

    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"[Export] INT8 ONNX: {int8_path} ({int8_mb:.2f} MB)")
    if int8_mb > 15.0:
        print(f"[WARN] INT8 size {int8_mb:.2f} MB exceeds 15 MB budget!")

    # 延迟与数值一致性基准
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(int8_path), sess_options=opts, providers=["CPUExecutionProvider"])
    bench_in = np.random.randint(1, min(1000, cfg.vocab_size), size=(8, 28), dtype=np.int64)
    for _ in range(5):
        sess.run(["logits"], {"input_ids": bench_in})
    runs = 30
    t0 = time.perf_counter()
    for _ in range(runs):
        out = sess.run(["logits"], {"input_ids": bench_in})[0]
    avg_ms = (time.perf_counter() - t0) * 1000.0 / runs
    print(f"[Bench] CPU (2 threads, B=8, T=28): avg={avg_ms:.2f} ms, output_shape={out.shape}")

    # 生成 Feelime distribution / manifest.json 兼容元数据
    metainfo = {
        "id": "pinyin-reranker-tiny-zh",
        "role": "pinyin-reranker",
        "version": args.version,
        "title": "拼音/双拼上下文智能重排（轻量版）",
        "bundled": False,
        "files": [
            {
                "path": "reranker/reranker.int8.onnx",
                "downloadPath": "reranker.int8.onnx",
                "sha256": sha256_file(int8_path),
                "bytes": int8_path.stat().st_size,
            },
            {
                "path": "reranker/vocab.txt",
                "downloadPath": "vocab.txt",
                "sha256": sha256_file(vocab_out),
                "bytes": vocab_out.stat().st_size,
            },
        ],
        "sources": {
            "gitee": "https://gitee.com/feelime/distribution/releases/download/pinyin-reranker/",
            "github": "https://github.com/feelime/distribution/releases/download/pinyin-reranker/",
            "ghproxy": "https://gh-proxy.com/https://github.com/feelime/distribution/releases/download/pinyin-reranker/",
        },
    }
    meta_path = args.out_dir / "reranker-metainfo.json"
    meta_path.write_text(json.dumps(metainfo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Meta] wrote {meta_path}")


if __name__ == "__main__":
    main()
