#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M0: 基于 libfeelime C API (ctypes) 的真实离线回放器（macOS / Linux / Colab 通用）。

直接加载编译好的 `libfeelime.dylib` 或 `libfeelime.so` 与 `pinyin.fpy` 索引，
为 `prepare_corpus.py` 产出的三布局（全拼 / 自然码双拼 / 九宫格）样本填充真实
候选池（`text, freq_score, spell_cost, cover_len, source`），自动完成
`top1_ok / in_pool / oop` 三分组并输出回放基线统计报告。

用法：
  python3 pipelines/p1-context-lm/replay_libfeelime.py \
    --lib /path/to/libfeelime.dylib \
    --fpy /path/to/pinyin.fpy \
    --ziranma-prism /path/to/ziranma_double_pinyin.prism.txt \
    --t9-prism /path/to/luna_pinyin.prism.txt \
    --in-jsonl work/m0/dev.jsonl \
    --out-jsonl work/m0-replayed/dev.jsonl \
    --max-candidates 24
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from opencc_t2s import OpenCCT2S
from replay_schema import (
    ReplayCandidate,
    ReplayRecord,
    classify_bucket,
    iter_replay_jsonl,
    write_replay_jsonl,
)

FE_T9 = 1


class FeCandidate(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("bytes", ctypes.c_size_t),
        ("consumed", ctypes.c_size_t),
        ("score", ctypes.c_float),
        ("single", ctypes.c_int),
    ]


class LibFeelimeEngine:
    """libfeelime 纯 C 接口的轻量 Python ctypes 封装。"""

    def __init__(
        self,
        lib_path: Path,
        fpy_path: Path,
        ziranma_prism: Optional[Path] = None,
        t9_prism: Optional[Path] = None,
        opencc_dir: Optional[Path] = None,
    ):
        self.t2s = OpenCCT2S(opencc_dir)
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.fe_validate.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.lib.fe_validate.restype = ctypes.c_int
        self.lib.fe_open.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint,
        ]
        self.lib.fe_open.restype = ctypes.c_void_p
        self.lib.fe_close.argtypes = [ctypes.c_void_p]
        self.lib.fe_close.restype = None
        self.lib.fe_query.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        self.lib.fe_query.restype = ctypes.c_int
        self.lib.fe_next.argtypes = [ctypes.c_void_p]
        self.lib.fe_next.restype = ctypes.c_int
        self.lib.fe_get.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(FeCandidate)]
        self.lib.fe_get.restype = ctypes.c_int

        # 保持只读缓冲区生命周期长于所有 fe_session
        raw = fpy_path.read_bytes()
        self.fpy_sha256 = hashlib.sha256(raw).hexdigest()
        self._buf = ctypes.create_string_buffer(raw, len(raw))
        self._size = len(raw)
        if not self.lib.fe_validate(ctypes.byref(self._buf), self._size):
            raise RuntimeError(f"fe_validate failed for {fpy_path}")

        self.sessions: Dict[str, ctypes.c_void_p] = {}
        self.sessions["full_pinyin"] = self._open_session(None, 0)
        if ziranma_prism and ziranma_prism.is_file():
            self.sessions["ziranma_shuangpin"] = self._open_session(ziranma_prism.read_bytes(), 0)
        if t9_prism and t9_prism.is_file():
            self.sessions["t9"] = self._open_session(t9_prism.read_bytes(), FE_T9)

    def _open_session(self, table_bytes: Optional[bytes], flags: int) -> ctypes.c_void_p:
        if table_bytes is None:
            sess = self.lib.fe_open(ctypes.byref(self._buf), self._size, None, 0, flags)
        else:
            sess = self.lib.fe_open(ctypes.byref(self._buf), self._size, table_bytes, len(table_bytes), flags)
        if not sess:
            raise RuntimeError(f"fe_open failed (flags={flags})")
        return sess

    def query(self, layout: str, keys: str, max_candidates: int = 24, full_consume_only: bool = True) -> List[ReplayCandidate]:
        sess = self.sessions.get(layout)
        if not sess:
            raise ValueError(f"layout {layout} session not initialized (missing prism table?)")
        kb = keys.encode("ascii")
        n = self.lib.fe_query(sess, kb, len(kb))
        if n <= 0:
            return []

        seen = set()
        out: List[ReplayCandidate] = []
        item = FeCandidate()

        def harvest(batch_n: int) -> None:
            for i in range(batch_n):
                if not self.lib.fe_get(sess, i, ctypes.byref(item)):
                    continue
                if full_consume_only and item.consumed != len(kb):
                    continue
                text = ctypes.string_at(item.text, item.bytes).decode("utf-8", errors="ignore")
                if self.t2s.active:
                    text = self.t2s.convert(text)
                key = (int(item.consumed), text)
                if key in seen:
                    continue
                seen.add(key)
                out.append(
                    ReplayCandidate(
                        text=text,
                        freq_score=round(float(item.score), 4),
                        spell_cost=0.0 if item.consumed == len(kb) else float(len(kb) - item.consumed),
                        cover_len=int(item.consumed),
                        source="char" if item.single else "dict",
                    )
                )
                if len(out) >= max_candidates:
                    return

        harvest(n)
        # 翻页直到凑足 max_candidates 或引擎无更多候选（最多翻 6 页防死循环）
        pages = 0
        while len(out) < max_candidates and pages < 6:
            more = self.lib.fe_next(sess)
            if more <= 0:
                break
            harvest(more)
            pages += 1
        return out

    def close(self) -> None:
        for sess in self.sessions.values():
            if sess:
                self.lib.fe_close(sess)
        self.sessions.clear()


def replay_file(
    engine: LibFeelimeEngine,
    in_path: Path,
    out_path: Path,
    max_candidates: int = 24,
    full_consume_only: bool = True,
) -> dict:
    replayed: List[ReplayRecord] = []
    stats = collections.defaultdict(lambda: collections.Counter())
    t0 = time.perf_counter()

    for rec in iter_replay_jsonl(in_path):
        if rec.layout not in engine.sessions:
            continue
        cands = engine.query(rec.layout, rec.keys, max_candidates=max_candidates, full_consume_only=full_consume_only)
        rec.candidates = cands
        rec.bucket = classify_bucket(rec.gold_text, cands)
        replayed.append(rec)
        c = stats[rec.layout]
        c["total"] += 1
        c[rec.bucket] += 1
        if any(x.text == rec.gold_text for x in cands[:5]):
            c["top5_ok"] += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    write_replay_jsonl(out_path, replayed)

    summary = {
        "input": str(in_path.name),
        "output": str(out_path.name),
        "fpy_sha256": engine.fpy_sha256,
        "max_candidates": max_candidates,
        "full_consume_only": full_consume_only,
        "total_records": len(replayed),
        "elapsed_ms": round(elapsed_ms, 2),
        "avg_query_ms": round(elapsed_ms / max(1, len(replayed)), 3),
        "by_layout": {},
    }
    for layout, c in sorted(stats.items()):
        tot = max(1, c["total"])
        summary["by_layout"][layout] = {
            "total": c["total"],
            "top1_ok": c["top1_ok"],
            "in_pool": c["in_pool"],
            "oop": c["oop"],
            "top1_rate": round(c["top1_ok"] / tot, 4),
            "top5_rate": round(c["top5_ok"] / tot, 4),
            "pool_coverage": round((c["top1_ok"] + c["in_pool"]) / tot, 4),
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay M0 JSONL through real host libfeelime C API")
    ap.add_argument("--lib", type=Path, required=True, help="libfeelime.dylib or libfeelime.so")
    ap.add_argument("--fpy", type=Path, required=True, help="pinyin.fpy index")
    ap.add_argument("--ziranma-prism", type=Path, default=None)
    ap.add_argument("--t9-prism", type=Path, default=None)
    ap.add_argument("--opencc-dir", type=Path, default=None, help="Feelime rime/opencc 目录，对齐端侧 SimplifiedDecoder")
    ap.add_argument("--in-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--max-candidates", type=int, default=24)
    ap.add_argument("--allow-partial", action="store_true", help="允许未消费全部按键的候选（默认仅保留全键消费候选）")
    ap.add_argument("--summary-json", type=Path, default=None)
    args = ap.parse_args()

    engine = LibFeelimeEngine(args.lib, args.fpy, args.ziranma_prism, args.t9_prism, opencc_dir=args.opencc_dir)
    try:
        summary = replay_file(
            engine,
            args.in_jsonl,
            args.out_jsonl,
            max_candidates=args.max_candidates,
            full_consume_only=not args.allow_partial,
        )
    finally:
        engine.close()

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
