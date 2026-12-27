#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2: 在 Google Colab GPU 上微调轻量中文纠错模型（MiniRBT-h256）并导出 INT8 ONNX（≤ 13MB）。

输入/输出契约（与 Kotlin OnnxAsrCorrector 逐项对齐）：
  inputs:  input_ids [1, T] (int64), attention_mask [1, T] (int64)
  outputs: logits    [1, T, vocab_size] (float32)

用法（Colab L4/A100）：
  pip install -q torch transformers datasets onnx onnxruntime
  python3 scripts/ml-train/asr-corrector/train_and_export.py \
    --data-dir work/asr-corrector/data \
    --base-model hfl/minirbt-h256 \
    --out-dir work/asr-corrector/dist
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForMaskedLM, AutoTokenizer


class CscDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_len: int = 64):
        self.rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        self.tok = tokenizer
        self.vocab = tokenizer.get_vocab()
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        src, tgt = row["src"], row["tgt"]
        # 严格逐字编码，确保与端侧单字下标对齐
        src_ids = [self.tok.cls_token_id] + [
            self.vocab.get(ch, self.tok.unk_token_id)
            for ch in src[: self.max_len - 2]
        ] + [self.tok.sep_token_id]
        tgt_ids = [self.tok.cls_token_id] + [
            self.vocab.get(ch, self.tok.unk_token_id)
            for ch in tgt[: self.max_len - 2]
        ] + [self.tok.sep_token_id]
        return src_ids, tgt_ids


def make_collate(pad_id: int):
    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), max_l), dtype=torch.long)
        labels = torch.full((len(batch), max_l), -100, dtype=torch.long)
        for i, (s, t) in enumerate(batch):
            l = len(s)
            inp[i, :l] = torch.tensor(s, dtype=torch.long)
            mask[i, :l] = 1
            labels[i, 1 : l - 1] = torch.tensor(t[1 : l - 1], dtype=torch.long)
        return inp, mask, labels

    return collate


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


class OnnxExportWrapper(torch.nn.Module):
    def __init__(self, mlm):
        super().__init__()
        self.mlm = mlm

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.mlm(input_ids=input_ids, attention_mask=attention_mask).logits


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune and export lightweight Chinese ASR corrector to INT8 ONNX")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--base-model", type=str, default="hfl/minirbt-h256")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--version", type=str, default="2026-12-27-v1")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForMaskedLM.from_pretrained(args.base_model).to(device)

    train_ds = CscDataset(args.data_dir / "train.jsonl", tokenizer, args.max_len)
    val_ds = CscDataset(args.data_dir / "val.jsonl", tokenizer, args.max_len)
    collate = make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, (inp, mask, labels) in enumerate(train_loader, 1):
            inp, mask, labels = inp.to(device), mask.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(input_ids=inp, attention_mask=mask).logits
            # 对错字位置额外加权（3x），提升纠错召回同时保持正常字稳定
            per_tok = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100, reduction="none")
            changed = ((labels != inp) & (labels != -100)).view(-1)
            weights = torch.where(changed, 3.0, 1.0)
            valid = (labels.view(-1) != -100).float()
            loss = (per_tok * weights * valid).sum() / valid.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
            if step % 200 == 0:
                print(f"[ASR-CSC] ep={ep} step={step}/{len(train_loader)} loss={total_loss/step:.4f}")

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inp, mask, labels in val_loader:
                inp, mask, labels = inp.to(device), mask.to(device), labels.to(device)
                logits = model(input_ids=inp, attention_mask=mask).logits
                val_loss += F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100).item()
        print(f"[ASR-CSC] ep={ep} val_loss={val_loss / max(1, len(val_loader)):.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    id2tok = [None] * len(tokenizer)
    for tok, idx in tokenizer.get_vocab().items():
        if 0 <= idx < len(id2tok):
            id2tok[idx] = tok
    (args.out_dir / "vocab.txt").write_text("\n".join(t or "[UNK]" for t in id2tok) + "\n", encoding="utf-8")
    fp32_path = args.out_dir / "asr-corrector.fp32.onnx"
    int8_path = args.out_dir / "asr-corrector.int8.onnx"
    vocab_path = args.out_dir / "vocab.txt"

    model.cpu().eval()
    wrapper = OnnxExportWrapper(model)
    dummy_ids = torch.randint(100, 1000, (1, 24), dtype=torch.long)
    dummy_mask = torch.ones((1, 24), dtype=torch.long)
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        },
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
    size_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"[Export] INT8 ASR Corrector: {int8_path} ({size_mb:.2f} MB)")

    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(int8_path), sess_options=opts, providers=["CPUExecutionProvider"])
    b_ids = np.ones((1, 32), dtype=np.int64)
    b_mask = np.ones((1, 32), dtype=np.int64)
    for _ in range(5):
        sess.run(["logits"], {"input_ids": b_ids, "attention_mask": b_mask})
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(["logits"], {"input_ids": b_ids, "attention_mask": b_mask})
    print(f"[Bench] CPU (2 threads, T=32): avg={(time.perf_counter()-t0)*1000/20:.2f} ms")

    metainfo = {
        "id": "asr-corrector-minirbt-zh",
        "role": "asr-corrector",
        "version": args.version,
        "title": "语音句尾同音字纠错（轻量版）",
        "bundled": False,
        "files": [
            {
                "path": "asr-corrector/asr-corrector.int8.onnx",
                "downloadPath": "asr-corrector.int8.onnx",
                "sha256": sha256_file(int8_path),
                "bytes": int8_path.stat().st_size,
            },
            {
                "path": "asr-corrector/vocab.txt",
                "downloadPath": "vocab.txt",
                "sha256": sha256_file(vocab_path),
                "bytes": vocab_path.stat().st_size,
            },
        ],
        "sources": {
            "gitee": "https://gitee.com/feelime/distribution/releases/download/asr-corrector/",
            "github": "https://github.com/feelime/distribution/releases/download/asr-corrector/",
            "ghproxy": "https://gh-proxy.com/https://github.com/feelime/distribution/releases/download/asr-corrector/",
        },
    }
    (args.out_dir / "asr-corrector-metainfo.json").write_text(
        json.dumps(metainfo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
