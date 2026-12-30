#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M0: libfeelime 离线回放数据契约（JSONL Schema、UTF-16 边界截断与三分组工具）。

严格遵循 Issue #1 约定：
- left_ctx 截取末尾 <= 20 个 UTF-16 单元，不跨行；
- right_ctx 截取开头 <= 8 个 UTF-16 单元，不跨行；
- 样本自动归类为 top1_ok / in_pool / oop（无答案组绝不强行标错误候选为正例）。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional

VALID_LAYOUTS = ("full_pinyin", "ziranma_shuangpin", "t9")
VALID_SPLITS = ("train", "dev", "blind_test", "nova_eval")
VALID_BUCKETS = ("top1_ok", "in_pool", "oop")


def truncate_utf16_left(text: str, max_units: int = 20) -> str:
    """不跨行，按末尾截取至多 max_units 个 UTF-16 码元。"""
    if not text:
        return ""
    line = text.rsplit("\n", 1)[-1].rsplit("\r", 1)[-1]
    units = 0
    keep: List[str] = []
    for ch in reversed(line):
        u = 2 if ord(ch) > 0xFFFF else 1
        if units + u > max_units:
            break
        keep.append(ch)
        units += u
    return "".join(reversed(keep))


def truncate_utf16_right(text: str, max_units: int = 8) -> str:
    """不跨行，按开头截取至多 max_units 个 UTF-16 码元。"""
    if not text:
        return ""
    line = text.split("\n", 1)[0].split("\r", 1)[0]
    units = 0
    keep: List[str] = []
    for ch in line:
        u = 2 if ord(ch) > 0xFFFF else 1
        if units + u > max_units:
            break
        keep.append(ch)
        units += u
    return "".join(keep)


@dataclass
class ReplayCandidate:
    text: str
    freq_score: float = 0.0
    spell_cost: float = 0.0
    cover_len: int = 0
    source: str = "dict"
    teacher_score: Optional[float] = None


@dataclass
class ReplayRecord:
    id: str
    split: str
    source: str
    layout: str
    left_ctx: str
    right_ctx: str
    keys: str
    syllables: List[str]
    gold_text: str
    candidates: List[ReplayCandidate] = field(default_factory=list)
    bucket: str = ""

    def normalize(self) -> "ReplayRecord":
        self.left_ctx = truncate_utf16_left(self.left_ctx, 20)
        self.right_ctx = truncate_utf16_right(self.right_ctx, 8)
        if not self.bucket:
            self.bucket = classify_bucket(self.gold_text, self.candidates)
        return self

    def validate(self) -> None:
        if self.split not in VALID_SPLITS:
            raise ValueError(f"invalid split: {self.split}")
        if self.layout not in VALID_LAYOUTS:
            raise ValueError(f"invalid layout: {self.layout}")
        if self.bucket not in VALID_BUCKETS:
            raise ValueError(f"invalid bucket: {self.bucket}")
        if not self.keys or not self.gold_text:
            raise ValueError(f"empty keys or gold_text in record {self.id}")
        if "\n" in self.left_ctx or "\n" in self.right_ctx:
            raise ValueError(f"context must not cross lines in record {self.id}")

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "ReplayRecord":
        cands = [ReplayCandidate(**c) for c in d.get("candidates", [])]
        rec = cls(
            id=d["id"],
            split=d["split"],
            source=d.get("source", "unknown"),
            layout=d["layout"],
            left_ctx=d.get("left_ctx", ""),
            right_ctx=d.get("right_ctx", ""),
            keys=d["keys"],
            syllables=list(d.get("syllables", [])),
            gold_text=d["gold_text"],
            candidates=cands,
            bucket=d.get("bucket", ""),
        )
        return rec.normalize()


def classify_bucket(gold_text: str, candidates: List[ReplayCandidate]) -> str:
    if not candidates:
        return "oop"
    if candidates[0].text == gold_text:
        return "top1_ok"
    for c in candidates[1:]:
        if c.text == gold_text:
            return "in_pool"
    return "oop"


def iter_replay_jsonl(path: Path) -> Iterable[ReplayRecord]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = ReplayRecord.from_dict(json.loads(line))
            rec.validate()
            yield rec


def write_replay_jsonl(path: Path, records: Iterable[ReplayRecord]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            rec.normalize()
            rec.validate()
            f.write(rec.to_json() + "\n")
            n += 1
    return n
