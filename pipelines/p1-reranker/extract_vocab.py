#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 Feelime 默认词库 (scripts/data/luna_pinyin.table.txt) 提取对齐的字符级词表。

输出格式：每行一个 token，行号即 token id（与 Kotlin CandidateReranker 逐行对齐）：
  0: <pad>
  1: <unk>
  2: <bos>
  3: <eos>
  4..: 常用 ASCII / 中英文标点 + 按默认词库加权词频排序的高频汉字，总计 vocab_size（默认 8192）。
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]

# 常见中英文标点与数字/字母（确保中英混输与标点上下文不落入 <unk>）
BASE_CHARS = (
    list("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + list(" ，。！？、；：""''（）《》【】—…·,.!?;:'\"()[]+-*/=%@#&_~")
)


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0xF900 <= cp <= 0xFAFF
    )


def extract_vocab(table_path: Path, vocab_size: int = 8192) -> tuple[list[str], dict]:
    char_freq: collections.Counter[str] = collections.Counter()
    word_count = 0

    with open(table_path, "r", encoding="utf-8") as f:
        for raw in f:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            text = parts[0]
            try:
                weight = int(parts[2]) if len(parts) >= 3 else 1
            except ValueError:
                weight = 1
            weight = max(weight, 1)
            word_count += 1
            # 单字与多字词共同贡献字符频次，对超高频做平滑避免单一虚词统治
            contrib = weight if len(text) == 1 else max(1, int(weight ** 0.7))
            for ch in text:
                if is_cjk(ch):
                    char_freq[ch] += contrib

    vocab: list[str] = []
    seen: set[str] = set()

    for tok in SPECIAL_TOKENS:
        vocab.append(tok)
        seen.add(tok)

    for ch in BASE_CHARS:
        if ch not in seen:
            vocab.append(ch)
            seen.add(ch)

    for ch, _ in char_freq.most_common():
        if len(vocab) >= vocab_size:
            break
        if ch not in seen:
            vocab.append(ch)
            seen.add(ch)

    stats = {
        "source_table": str(table_path),
        "parsed_entries": word_count,
        "unique_cjk_in_table": len(char_freq),
        "vocab_size": len(vocab),
        "cjk_covered": sum(1 for t in vocab[len(SPECIAL_TOKENS):] if len(t) == 1 and is_cjk(t)),
    }
    return vocab, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract aligned char vocab from Feelime luna_pinyin.table.txt")
    ap.add_argument("--table", type=Path, default=Path("scripts/data/luna_pinyin.table.txt"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vocab-size", type=int, default=8192)
    args = ap.parse_args()

    vocab, stats = extract_vocab(args.table, vocab_size=args.vocab_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for tok in vocab:
            f.write(tok + "\n")

    stats_path = args.out.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Vocab] wrote {len(vocab)} tokens to {args.out} (CJK covered={stats['cjk_covered']}/{stats['unique_cjk_in_table']})")


if __name__ == "__main__":
    main()
