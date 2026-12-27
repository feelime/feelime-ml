#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2: 基于 Feelime 默认词库 (luna_pinyin.table.txt) 构造同音/近音 ASR 纠错训练对。

特点：
- 从默认词库提取单字与双字词的拼音映射，生成同音 + 常见模糊音（平翘舌、前后鼻音、n/l）混淆表。
- 保留 40% 无错原句作为负样本，防止模型过度修改正确文本。
- 所有样本保证 len(src) == len(tgt)，与端侧等长字符级纠错模型及安全护栏严格对齐。

用法：
  python3 scripts/ml-train/asr-corrector/build_confusion_data.py \
    --table scripts/data/luna_pinyin.table.txt \
    --out-dir work/asr-corrector/data \
    --num-samples 80000
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple


def normalize_fuzzy_pinyin(py: str) -> str:
    """将拼音映射到近似模糊音桶，模拟口语/方言导致的 Paraformer 近音误识。"""
    s = py
    if s.startswith(("zh", "ch", "sh")):
        s = s[0] + s[2:]
    if s.startswith("l"):
        s = "n" + s[1:]
    if s.endswith(("ang", "eng", "ing")):
        s = s[:-1]
    return s


def load_char_confusion(table_path: Path, min_freq: int = 300) -> Dict[str, List[str]]:
    exact_py: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
    fuzzy_py: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
    char_py: Dict[str, str] = {}

    with open(table_path, "r", encoding="utf-8") as f:
        for raw in f:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            word, code = parts[0], parts[1]
            if len(word) != 1 or not (0x4E00 <= ord(word) <= 0x9FFF):
                continue
            try:
                freq = int(parts[2])
            except ValueError:
                continue
            if freq < min_freq:
                continue
            exact_py[code].append((word, freq))
            fuzzy_py[normalize_fuzzy_pinyin(code)].append((word, freq))
            if word not in char_py:
                char_py[word] = code

    confusion: Dict[str, List[str]] = {}
    for ch, py in char_py.items():
        cands = [w for w, _ in sorted(exact_py[py], key=lambda x: -x[1]) if w != ch][:10]
        if len(cands) < 4:
            fpy = normalize_fuzzy_pinyin(py)
            for w, _ in sorted(fuzzy_py[fpy], key=lambda x: -x[1]):
                if w != ch and w not in cands:
                    cands.append(w)
                if len(cands) >= 10:
                    break
        if cands:
            confusion[ch] = cands
    return confusion


def corrupt_sentence(sent: str, confusion: Dict[str, List[str]], rng: random.Random) -> str:
    chars = list(sent)
    positions = [i for i, c in enumerate(chars) if c in confusion]
    if not positions:
        return sent
    # 40% 保持原句不变（强抑制误改）
    if rng.random() < 0.40:
        return sent
    n_edits = 1 if rng.random() < 0.72 else min(2, len(positions))
    for pos in rng.sample(positions, k=n_edits):
        chars[pos] = rng.choice(confusion[chars[pos]])
    return "".join(chars)


def stream_sentences(local_corpus: Path | None, hf_dataset: str | None, limit: int) -> List[str]:
    sents: List[str] = []
    split_re = re.compile(r"[。！？\n]+")
    if local_corpus and local_corpus.is_file():
        with open(local_corpus, "r", encoding="utf-8") as f:
            for line in f:
                for seg in split_re.split(line):
                    seg = seg.strip()
                    if 6 <= len(seg) <= 48:
                        sents.append(seg)
                        if len(sents) >= limit:
                            return sents
    if hf_dataset and len(sents) < limit:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(hf_dataset, split="train", streaming=True)
        for row in ds:
            for key in ("text", "content", "output", "sentence"):
                val = row.get(key)
                if isinstance(val, str):
                    for seg in split_re.split(val):
                        seg = seg.strip()
                        if 6 <= len(seg) <= 48:
                            sents.append(seg)
                            if len(sents) >= limit:
                                return sents
    return sents


def main() -> None:
    ap = argparse.ArgumentParser(description="Build homophone confusion data for Feelime ASR corrector")
    ap.add_argument("--table", type=Path, default=Path("scripts/data/luna_pinyin.table.txt"))
    ap.add_argument("--local-corpus", type=Path, default=None)
    ap.add_argument("--hf-dataset", type=str, default="pleisto/wikipedia-cn-20230720-filtered")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-samples", type=int, default=80000)
    args = ap.parse_args()

    confusion = load_char_confusion(args.table)
    print(f"[ASR-Data] built confusion table for {len(confusion)} CJK chars")

    sents = stream_sentences(args.local_corpus, args.hf_dataset, args.num_samples)
    rng = random.Random(2026)
    rng.shuffle(sents)
    val_n = max(500, min(3000, len(sents) // 20))
    splits = [("val.jsonl", sents[:val_n]), ("train.jsonl", sents[val_n:])]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fname, subset in splits:
        out_path = args.out_dir / fname
        with open(out_path, "w", encoding="utf-8") as f:
            for tgt in subset:
                src = corrupt_sentence(tgt, confusion, rng)
                f.write(json.dumps({"src": src, "tgt": tgt}, ensure_ascii=False) + "\n")
        print(f"[ASR-Data] wrote {len(subset)} pairs -> {out_path}")


if __name__ == "__main__":
    main()
