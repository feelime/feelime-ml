#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Feelime 端侧对齐的 OpenCC t2s（繁转简）轻量实现。

优先直接加载 Feelime 仓库内 `app/src/main/assets/engine-data/rime/opencc/` 的
`TSPhrases.txt` 与 `TSCharacters.txt`（零外部 C 依赖，与端侧 `SimplifiedDecoder`
完全同源）；若未传入 `--opencc-dir` 且环境安装了 `opencc`，则自动回退到
`opencc.OpenCC("t2s")`。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Set


class OpenCCT2S:
    """最长词组匹配 + 单字映射的 OpenCC t2s 转换器。"""

    def __init__(self, opencc_dir: Optional[Path] = None):
        self.phrases: Dict[str, str] = {}
        self.chars: Dict[str, str] = {}
        self.max_phrase_len: int = 1
        self.strict_trad_chars: Set[str] = set()
        self._py_opencc = None

        if opencc_dir is not None and opencc_dir.is_dir():
            self._load_dir(opencc_dir)
        else:
            try:
                import opencc  # type: ignore

                self._py_opencc = opencc.OpenCC("t2s")
            except Exception:
                self._py_opencc = None

    def _load_tsv(self, path: Path) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        if not path.is_file():
            return mapping
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "\t" not in line:
                    continue
                k, v = line.split("\t", 1)
                first = v.strip().split(" ")[0]
                if k and first:
                    mapping[k] = first
        return mapping

    def _load_dir(self, opencc_dir: Path) -> None:
        self.phrases = self._load_tsv(opencc_dir / "TSPhrases.txt")
        self.chars = self._load_tsv(opencc_dir / "TSCharacters.txt")
        if self.phrases:
            self.max_phrase_len = max(len(k) for k in self.phrases)
        for k, v in self.chars.items():
            if len(k) == 1 and k != v:
                self.strict_trad_chars.add(k)

    @property
    def active(self) -> bool:
        return bool(self.phrases or self.chars or self._py_opencc is not None)

    def convert(self, text: str) -> str:
        if not text:
            return text
        if self._py_opencc is not None and not self.chars:
            return self._py_opencc.convert(text)
        if not self.phrases and not self.chars:
            return text

        n = len(text)
        out = []
        i = 0
        max_l = self.max_phrase_len
        phrases = self.phrases
        chars = self.chars
        while i < n:
            matched = False
            if phrases:
                upper = min(max_l, n - i)
                for l in range(upper, 1, -1):
                    sub = text[i : i + l]
                    rep = phrases.get(sub)
                    if rep is not None:
                        out.append(rep)
                        i += l
                        matched = True
                        break
            if not matched:
                ch = text[i]
                out.append(chars.get(ch, ch))
                i += 1
        return "".join(out)

    def has_residual_traditional(self, text: str) -> bool:
        """检查繁转简后是否仍残留严格繁体/异体字。"""
        if not self.strict_trad_chars:
            return False
        return any(ch in self.strict_trad_chars for ch in text)
