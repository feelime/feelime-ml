#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M0: 可复现中文语料切分、跨集合近重复过滤与三布局按键生成工具。

特性（严格遵循 Issue #1 要求）：
1. 按文档 ID 稳定哈希先划分 train / dev / blind_test，再切分句子，杜绝跨集文档泄漏。
2. 跨集合（dev/blind_test vs train）执行字符 5-gram Jaccard 近重复过滤，防止隐性重合。
3. 基于上下文多音字读音（pypinyin 词组模式）生成三布局按键：
   - full_pinyin（连续全拼，无分隔）
   - ziranma_shuangpin（自然码双拼）
   - t9（九宫格数字键 2–9）
4. 输出完整 manifest.json（许可声明、来源、过滤规则、各集合统计与 SHA-256）。

用法：
  pip install -q pypinyin
  python3 pipelines/p1-context-lm/prepare_corpus.py \
    --input-jsonl raw_docs.jsonl \
    --source-name "open-zh-dialogue" \
    --license "Apache-2.0" \
    --out-dir work/m0-corpus
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

from opencc_t2s import OpenCCT2S
from replay_schema import ReplayRecord, truncate_utf16_left, truncate_utf16_right, write_replay_jsonl

SENT_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")
PURE_ZH_RE = re.compile(r"^[\u4e00-\u9fff]+$")

# 自然码双拼映射表（与 Feelime 内置自然码方案一致）
ZIRANMA_INITIALS: Dict[str, str] = {
    "zh": "v", "ch": "i", "sh": "u",
}
ZIRANMA_FINALS: Dict[str, str] = {
    "a": "a", "o": "o", "e": "e", "i": "i", "u": "u", "v": "v",
    "ai": "l", "ei": "z", "ui": "v", "ao": "k", "ou": "b", "iu": "q",
    "ie": "x", "ve": "t", "ue": "t", "an": "j", "en": "f", "in": "n",
    "un": "p", "vn": "p", "ang": "h", "eng": "g", "ing": "y", "ong": "s",
    "ia": "w", "ua": "w", "iao": "c", "ian": "m", "iang": "d", "uang": "d",
    "iong": "s", "uo": "o", "uan": "r", "van": "r", "uai": "y",
}
ZIRANMA_ZERO: Dict[str, str] = {
    "a": "aa", "o": "oo", "e": "ee", "ai": "ai", "ei": "ei", "ao": "ao",
    "ou": "ou", "an": "an", "en": "en", "ang": "ah", "eng": "eg", "er": "er",
}

T9_MAP = str.maketrans(
    "abcdefghijklmnopqrstuvwxyz",
    "22233344455566677778889999",
)


def syllable_to_ziranma(syl: str) -> str:
    s = syl.lower().replace("ü", "v")
    if s in ZIRANMA_ZERO:
        return ZIRANMA_ZERO[s]
    if s[:2] in ZIRANMA_INITIALS:
        ini, fin = ZIRANMA_INITIALS[s[:2]], s[2:]
    elif s and s[0] in "bpmfdtnlgkhjqxrzcsyw":
        ini, fin = s[0], s[1:]
    else:
        return s[:2]
    # j/q/x/y 后的 u 实际为 v（ju->jv, jue->jve, juan->jvan, jun->jvn）
    if ini in "jqxy" and fin.startswith("u"):
        fin = "v" + fin[1:]
    return ini + ZIRANMA_FINALS.get(fin, fin[:1])


def text_to_syllables(text: str) -> List[str]:
    """基于 pypinyin 词组模式获取上下文多音字无声调拼音。"""
    from pypinyin import Style, pinyin  # type: ignore

    raw = pinyin(text, style=Style.NORMAL, heteronym=False, errors="ignore")
    out: List[str] = []
    for item in raw:
        if not item:
            continue
        syl = re.sub(r"[^a-zvü]", "", item[0].lower().replace("ü", "v"))
        if syl:
            out.append(syl)
    return out


def encode_layout_keys(syllables: List[str], layout: str) -> str:
    if layout == "full_pinyin":
        return "".join(s.replace("v", "v") for s in syllables)
    if layout == "ziranma_shuangpin":
        return "".join(syllable_to_ziranma(s) for s in syllables)
    if layout == "t9":
        return "".join(syllables).replace("v", "u").translate(T9_MAP)
    raise ValueError(f"unsupported layout: {layout}")


def doc_split(doc_id: str, dev_ratio: float = 0.05, test_ratio: float = 0.05) -> str:
    h = int(hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_ratio:
        return "blind_test"
    if h < test_ratio + dev_ratio:
        return "dev"
    return "train"


def char_ngrams(text: str, n: int = 5) -> Set[str]:
    if len(text) < n:
        return {text}
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def build_samples_from_docs(
    docs: List[dict],
    source_name: str,
    layouts: List[str],
    min_seg_len: int = 2,
    max_seg_len: int = 16,
    seed: int = 2026,
    t2s: OpenCCT2S | None = None,
) -> Tuple[Dict[str, List[ReplayRecord]], dict]:
    rng = random.Random(seed)
    split_sents: Dict[str, List[Tuple[str, str, str, str, str]]] = {"train": [], "dev": [], "blind_test": []}
    trad_filtered = 0

    # 1. 先按文档划分，再做 OpenCC t2s 繁转简并切句，保留句内前后文
    for idx, doc in enumerate(docs):
        doc_id = str(doc.get("doc_id") or f"doc{idx:06d}")
        doc_src = str(doc.get("source") or source_name)
        sp = doc_split(doc_id)
        text = str(doc.get("text", ""))
        if t2s is not None and t2s.active:
            text = t2s.convert(text)
        sents = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
        for s_idx, sent in enumerate(sents):
            # 抽取纯中文片段用于首轮完整输入评估
            zh_runs = re.findall(r"[\u4e00-\u9fff]{2,32}", sent)
            if not zh_runs:
                continue
            target = max(zh_runs, key=len)
            if len(target) > max_seg_len:
                start = rng.randint(0, len(target) - max_seg_len)
                seg_len = rng.randint(min_seg_len, max_seg_len)
                gold = target[start : start + seg_len]
                pos = sent.find(gold)
            else:
                gold = target
                pos = sent.find(gold)
            if len(gold) < min_seg_len or not PURE_ZH_RE.match(gold):
                continue
            if t2s is not None and t2s.has_residual_traditional(gold):
                trad_filtered += 1
                continue
            prev_sent = sents[s_idx - 1] if s_idx > 0 else ""
            left = truncate_utf16_left((prev_sent + "，" if prev_sent else "") + sent[:pos], 20)
            right = truncate_utf16_right(sent[pos + len(gold) :], 8)
            split_sents[sp].append((f"{doc_id}-s{s_idx:03d}", doc_src, left, gold, right))

    # 2. 跨集合近重复过滤：用 dev + blind_test 的 5-gram 指纹剔除 train 中高度重叠句
    eval_exact: Set[str] = set()
    eval_5grams: Set[str] = set()
    for sp in ("dev", "blind_test"):
        for _, _, _, gold, _ in split_sents[sp]:
            eval_exact.add(gold)
            eval_5grams.update(char_ngrams(gold, 5))

    filtered_train = []
    dedup_dropped = 0
    for item in split_sents["train"]:
        gold = item[3]
        if gold in eval_exact:
            dedup_dropped += 1
            continue
        ngs = char_ngrams(gold, 5)
        overlap = len(ngs & eval_5grams) / max(1, len(ngs))
        if overlap >= 0.60:
            dedup_dropped += 1
            continue
        filtered_train.append(item)
    split_sents["train"] = filtered_train

    # 3. 生成三布局按键记录（candidates 为空，等待 libfeelime 回放填充）
    records_by_split: Dict[str, List[ReplayRecord]] = {"train": [], "dev": [], "blind_test": []}
    source_counts: Dict[str, int] = {}
    for sp, items in split_sents.items():
        for rec_id, doc_src, left, gold, right in items:
            syls = text_to_syllables(gold)
            if len(syls) != len(gold):
                continue
            for layout in layouts:
                keys = encode_layout_keys(syls, layout)
                if not keys:
                    continue
                records_by_split[sp].append(
                    ReplayRecord(
                        id=f"{rec_id}-{layout}",
                        split=sp,
                        source=doc_src,
                        layout=layout,
                        left_ctx=left,
                        right_ctx=right,
                        keys=keys,
                        syllables=syls,
                        gold_text=gold,
                        candidates=[],
                        bucket="oop",
                    )
                )
                source_counts[doc_src] = source_counts.get(doc_src, 0) + 1

    stats = {
        "docs_total": len(docs),
        "t2s_active": bool(t2s and t2s.active),
        "trad_residual_filtered": trad_filtered,
        "dedup_dropped_from_train": dedup_dropped,
        "counts_by_split": {k: len(v) for k, v in records_by_split.items()},
        "counts_by_source": source_counts,
    }
    return records_by_split, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="M0 corpus splitter, near-dedup & 3-layout key generator")
    ap.add_argument("--input-jsonl", type=Path, required=True, help="每行包含 {doc_id, text}")
    ap.add_argument("--source-name", type=str, required=True)
    ap.add_argument("--license", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--layouts", nargs="+", default=["full_pinyin", "ziranma_shuangpin", "t9"])
    ap.add_argument("--opencc-dir", type=Path, default=None, help="Feelime rime/opencc 目录（含 TSPhrases.txt / TSCharacters.txt）")
    args = ap.parse_args()

    t2s = OpenCCT2S(args.opencc_dir)
    docs = [json.loads(l) for l in open(args.input_jsonl, encoding="utf-8") if l.strip()]
    by_split, stats = build_samples_from_docs(docs, args.source_name, args.layouts, t2s=t2s)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    file_hashes = {}
    for sp, recs in by_split.items():
        out_path = args.out_dir / f"{sp}.jsonl"
        write_replay_jsonl(out_path, recs)
        file_hashes[out_path.name] = {"records": len(recs), "sha256": sha256_file(out_path)}

    manifest = {
        "source": args.source_name,
        "license": args.license,
        "layouts": args.layouts,
        "dedup_rule": "document-level split before sentence segmentation; cross-split 5-gram overlap >= 0.60 dropped from train",
        "stats": stats,
        "files": file_hashes,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
