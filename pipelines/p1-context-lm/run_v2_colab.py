#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Issue #1 第二轮优化端到端 Colab 编排脚本：M0 v2（OpenCC 繁转简 + 多源语料）→ M1 v0.4.1 → M2 v0.5.1。

流程：
1. 编译真实 `libfeelime.so` 并打包 `pinyin.fpy`，加载 Feelime 内置 `rime/opencc`；
2. 采集多源开源中文语料（百科 + 对话/指令 + 口语问答），经 OpenCC `t2s` 繁转简 + 残留繁体过滤 +
   文档级切分与跨集 5-gram 去重；
3. 真实 `libfeelime` + `SimplifiedDecoder` 回放三布局，自动校验 `dev` 池覆盖率回到 60%–80% 合理区间；
4. 训练并三端导出 **M1 v0.4.1**（`electra-rtd-m1-{cpu.int8, webgpu.fp16, npu-12x32.fp32, npu-24x32.fp32}.onnx`），
   自动校验 6/6 诊断用例 + 零 `Erf/Where/Equal`；
5. 训练并三端导出 **M2 v0.5.1**（`minirbt-mlm-m2-{cpu.int8, webgpu.fp16, npu-1x32.fp32}.onnx`）；
6. 分别打包 `/content/feelime-m1-v0.4.1-dist.zip` 与 `/content/feelime-m2-v0.5.1-dist.zip`。
"""
from __future__ import annotations

import json
import os
import subprocess
import zipfile
from pathlib import Path

WORK = Path(os.environ.get("WORK_DIR", "/content/work-v2"))
FEELIME = WORK / "feelime-main"
SCRIPT_DIR = Path(__file__).resolve().parent


def sh(cmd: str) -> None:
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def collect_multisource_corpus(out_jsonl: Path) -> dict:
    """流式拉取多源开源中文语料（CC-BY-SA / Apache-2.0），单源失败自动降级不中断。"""
    from datasets import load_dataset  # type: ignore

    docs = []
    counts = {}

    # 1. 中文百科（wikimedia/wikipedia 20231101.zh，后续统一 OpenCC t2s）
    try:
        ds = load_dataset("wikimedia/wikipedia", "20231101.zh", split="train", streaming=True)
        n = 0
        for i, r in enumerate(ds):
            if n >= 1800:
                break
            txt = (r.get("text") or "").strip()
            if len(txt) >= 60:
                docs.append({"doc_id": f"wiki-{i:06d}", "source": "wikipedia-zh", "text": txt[:2000]})
                n += 1
        counts["wikipedia-zh"] = n
    except Exception as e:
        print(f"[WARN] wikipedia-zh skipped: {e}", flush=True)

    # 2. 中文对话/日常问答（BelleGroup/train_0.5M_CN，Apache-2.0）
    try:
        ds = load_dataset("BelleGroup/train_0.5M_CN", split="train", streaming=True)
        n = 0
        for i, r in enumerate(ds):
            if n >= 4000:
                break
            ins = (r.get("instruction") or "").strip()
            inp = (r.get("input") or "").strip()
            out = (r.get("output") or "").strip()
            txt = "。".join(x for x in (ins, inp, out) if x)
            if len(txt) >= 20:
                docs.append({"doc_id": f"belle-{i:06d}", "source": "belle-dialogue-zh", "text": txt[:1000]})
                n += 1
        counts["belle-dialogue-zh"] = n
    except Exception as e:
        print(f"[WARN] belle-dialogue-zh skipped: {e}", flush=True)

    # 3. 口语/社区短句（shibing624/nli_zh LCQMC，日常口语问句）
    try:
        ds = load_dataset("shibing624/nli_zh", "LCQMC", split="train", streaming=True)
        n = 0
        for i, r in enumerate(ds):
            if n >= 4000:
                break
            s1 = (r.get("sentence1") or "").strip()
            s2 = (r.get("sentence2") or "").strip()
            txt = "。".join(x for x in (s1, s2) if x)
            if len(txt) >= 12:
                docs.append({"doc_id": f"lcqmc-{i:06d}", "source": "lcqmc-spoken-zh", "text": txt})
                n += 1
        counts["lcqmc-spoken-zh"] = n
    except Exception as e:
        print(f"[WARN] lcqmc-spoken-zh skipped: {e}", flush=True)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[Corpus] collected {len(docs)} docs: {counts}", flush=True)
    return counts


def pack_zip(src_dir: Path, zip_path: Path, filenames: list[str]) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in filenames:
            p = src_dir / name
            if p.is_file():
                zf.write(p, arcname=name)
    print(f"[ZIP] {zip_path} ({zip_path.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)

    # 1. 编译 libfeelime.so + 打包 pinyin.fpy
    if not (FEELIME / "build/native/libfeelime.so").is_file():
        sh(f"rm -rf {FEELIME} && git clone --depth 1 https://github.com/feelime/feelime.git {FEELIME}")
        sh(f"cmake -S {FEELIME}/libfeelime -B {FEELIME}/build/native -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release")
        sh(f"cmake --build {FEELIME}/build/native --parallel")
        sh(f"python3 -B {FEELIME}/libfeelime/tools/pack.py {FEELIME}/scripts/data/luna_pinyin.table.txt {FEELIME}/build/native/pinyin.fpy")

    opencc_dir = FEELIME / "app/src/main/assets/engine-data/rime/opencc"
    raw_docs = WORK / "raw_multisource.jsonl"
    if not raw_docs.is_file():
        # 用独立子进程 + os._exit(0) 避免 datasets streaming 退出挂起
        sh(
            f"python3 -c \"import os, sys; sys.path.insert(0, '{SCRIPT_DIR}'); "
            f"from pathlib import Path; from run_v2_colab import collect_multisource_corpus; "
            f"collect_multisource_corpus(Path('{raw_docs}')); os._exit(0)\""
        )

    # 2. M0 v2: OpenCC t2s + 残留繁体过滤 + 三布局切分
    m0_raw = WORK / "m0-raw"
    if not (m0_raw / "train.jsonl").is_file():
        sh(
            f"python3 {SCRIPT_DIR / 'prepare_corpus.py'} "
            f"--input-jsonl {raw_docs} "
            f"--source-name multisource-zh-simplified "
            f"--license 'CC-BY-SA-4.0 / Apache-2.0' "
            f"--opencc-dir {opencc_dir} "
            f"--out-dir {m0_raw} "
            f"--layouts full_pinyin ziranma_shuangpin t9"
        )

    # 3. 真实 libfeelime + SimplifiedDecoder 回放（train 30k / dev 1.5k / blind_test 1.5k）
    m0_rep = WORK / "m0-replayed"
    m0_rep.mkdir(parents=True, exist_ok=True)
    for sp, limit in (("train", 30000), ("dev", 1500), ("blind_test", 1500)):
        out_p = m0_rep / f"{sp}.jsonl"
        if not out_p.is_file():
            sub_p = m0_raw / f"{sp}_sub.jsonl"
            sh(f"head -n {limit} {m0_raw / f'{sp}.jsonl'} > {sub_p}")
            sh(
                f"python3 {SCRIPT_DIR / 'replay_libfeelime.py'} "
                f"--lib {FEELIME}/build/native/libfeelime.so "
                f"--fpy {FEELIME}/build/native/pinyin.fpy "
                f"--ziranma-prism {FEELIME}/app/src/main/assets/engine-data/rime/ziranma_double_pinyin.prism.txt "
                f"--t9-prism {FEELIME}/app/src/main/assets/engine-data/rime/luna_pinyin.prism.txt "
                f"--opencc-dir {opencc_dir} "
                f"--in-jsonl {sub_p} "
                f"--out-jsonl {out_p} "
                f"--max-candidates 24 "
                f"--summary-json {m0_rep / f'{sp}-summary.json'}"
            )

    # 4. M1 v0.4.1 训练 + 三端导出
    m1_out = WORK / "m1-v0.4.1"
    sh(
        f"PYTHONUNBUFFERED=1 python3 {SCRIPT_DIR / 'train_m1_reranker.py'} "
        f"--train-jsonl {m0_rep / 'train.jsonl'} "
        f"--dev-jsonl {m0_rep / 'dev.jsonl'} "
        f"--blind-jsonl {m0_rep / 'blind_test.jsonl'} "
        f"--out-dir {m1_out} "
        f"--epochs 3 --lr 2e-5 --anti-regress-weight 1.5 --grad-accum 16"
    )
    sh(f"cp {m0_rep / 'dev-summary.json'} {m0_rep / 'blind_test-summary.json'} {m0_raw / 'manifest.json'} {m1_out}/")
    pack_zip(
        m1_out,
        Path("/content/feelime-m1-v0.4.1-dist.zip"),
        [
            "electra-rtd-m1-cpu.int8.onnx",
            "electra-rtd-m1-webgpu.fp16.onnx",
            "electra-rtd-m1-npu-12x32.fp32.onnx",
            "electra-rtd-m1-npu-24x32.fp32.onnx",
            "context.vocab",
            "m1-rtd-eval-report.json",
            "m1-rtd-export-meta.json",
            "dev-summary.json",
            "blind_test-summary.json",
            "manifest.json",
        ],
    )

    # 5. M2 v0.5.1 (MiniRBT-h256 + MacBERT 蒸馏) 训练 + 三端导出
    m2_out = WORK / "m2-v0.5.1"
    sh(
        f"PYTHONUNBUFFERED=1 python3 {SCRIPT_DIR / 'train_m2_mlm_distill.py'} "
        f"--opencc-dir {opencc_dir} "
        f"--train-jsonl {m0_rep / 'train.jsonl'} "
        f"--dev-jsonl {m0_rep / 'dev.jsonl'} "
        f"--blind-jsonl {m0_rep / 'blind_test.jsonl'} "
        f"--out-dir {m2_out} "
        f"--epochs 3 --batch-size 48 --lr 5e-5 --distill-alpha 0.35"
    )
    pack_zip(
        m2_out,
        Path("/content/feelime-m2-v0.5.1-dist.zip"),
        [
            "minirbt-mlm-m2-cpu.int8.onnx",
            "minirbt-mlm-m2-webgpu.fp16.onnx",
            "minirbt-mlm-m2-npu-1x32.fp32.onnx",
            "han_vocab.txt",
            "m2-mlm-eval-report.json",
            "m2-mlm-export-meta.json",
        ],
    )
    print("\n=== ALL V2 PIPELINES DONE ===", flush=True)


if __name__ == "__main__":
    main()
