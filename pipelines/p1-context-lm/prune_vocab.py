#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M1: 按 Feelime 默认词库裁剪中文预训练编码器词表（21,128 → ~9,000 token）。

收益：
- 直接削减 Embedding 与 LM Head 体积约 55%（典型可省 6–10 MiB，INT8 后轻松压入 ≤30 MiB）；
- 完整保留保留词条的预训练权重，零冷启动损失；
- 输出标准 HuggingFace 目录 + vocab.txt，可直接供 M1 判别器与 M2 联合生成模型加载。

用法：
  python3 pipelines/p1-context-lm/prune_vocab.py \
    --base-model hfl/minirbt-h256 \
    --table /path/to/feelime/scripts/data/luna_pinyin.table.txt \
    --target-vocab 9000 \
    --out-dir work/pruned-encoder
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import List

import torch
from transformers import AutoModel, AutoTokenizer

SPECIAL_KEEP = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
ASCII_PUNCT = list(
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "，。！？、；：""''（）《》【】—…·,.!?;:'\"()[]+-*/=%@#&_~ "
)


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF


def rank_lexicon_chars(table_path: Path) -> List[str]:
    freq: collections.Counter[str] = collections.Counter()
    with open(table_path, "r", encoding="utf-8") as f:
        for raw in f:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            text = parts[0]
            try:
                w = max(1, int(parts[2])) if len(parts) >= 3 else 1
            except ValueError:
                w = 1
            contrib = w if len(text) == 1 else max(1, int(w ** 0.7))
            for ch in text:
                if is_cjk(ch):
                    freq[ch] += contrib
    return [ch for ch, _ in freq.most_common()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Prune Chinese pretrained encoder vocab aligned with Feelime lexicon")
    ap.add_argument("--base-model", type=str, default="hfl/minirbt-h256")
    ap.add_argument("--table", type=Path, required=True, help="Feelime luna_pinyin.table.txt")
    ap.add_argument("--target-vocab", type=int, default=9000)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base_model)
    orig_vocab = tok.get_vocab()
    ranked_cjk = rank_lexicon_chars(args.table)

    keep_tokens: List[str] = []
    seen = set()

    def add_if_exists(t: str) -> None:
        if t in orig_vocab and t not in seen and len(keep_tokens) < args.target_vocab:
            keep_tokens.append(t)
            seen.add(t)

    for t in SPECIAL_KEEP:
        add_if_exists(t)
    for ch in ASCII_PUNCT:
        add_if_exists(ch)
    for ch in ranked_cjk:
        add_if_exists(ch)

    old_ids = [orig_vocab[t] for t in keep_tokens]
    model = AutoModel.from_pretrained(args.base_model)

    with torch.no_grad():
        old_emb = model.embeddings.word_embeddings.weight.data
        new_emb = old_emb[old_ids].clone()
        model.config.vocab_size = len(keep_tokens)
        new_layer = torch.nn.Embedding(len(keep_tokens), old_emb.shape[1], padding_idx=0)
        new_layer.weight.data.copy_(new_emb)
        model.embeddings.word_embeddings = new_layer

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir)
    (args.out_dir / "vocab.txt").write_text("\n".join(keep_tokens) + "\n", encoding="utf-8")

    meta = {
        "base_model": args.base_model,
        "orig_vocab_size": len(orig_vocab),
        "pruned_vocab_size": len(keep_tokens),
        "cjk_kept": sum(1 for t in keep_tokens if len(t) == 1 and is_cjk(t)),
        "embedding_dim": int(new_emb.shape[1]),
        "fp32_embedding_saved_mb": round((len(orig_vocab) - len(keep_tokens)) * int(new_emb.shape[1]) * 4 / (1024 * 1024), 2),
    }
    (args.out_dir / "prune-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
