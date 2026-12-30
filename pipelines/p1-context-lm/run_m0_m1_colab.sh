#!/usr/bin/env bash
# 在 Linux / Google Colab 上一键编译 libfeelime.so、生成索引、跑通 M0 真实回放、
# 跑零微调 ELECTRA-small RTD 基线对照，并启动 M1 RTD 判别器微调与 Gather+MatMul INT8 导出。
# 用法：
#   bash pipelines/p1-context-lm/run_m0_m1_colab.sh /content/work-m0-m1
set -euo pipefail

WORK_DIR="${1:-work/m0-m1}"
FEELIME_REPO="$WORK_DIR/feelime-main"
mkdir -p "$WORK_DIR"

echo "[1/5] Clone feelime/feelime main & build libfeelime.so + pinyin.fpy"
if [ ! -d "$FEELIME_REPO/.git" ]; then
  git clone --depth 1 https://github.com/feelime/feelime.git "$FEELIME_REPO"
fi
cmake -S "$FEELIME_REPO/libfeelime" -B "$FEELIME_REPO/build/native" -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$FEELIME_REPO/build/native" --parallel
ctest --test-dir "$FEELIME_REPO/build/native" --output-on-failure
python3 -B "$FEELIME_REPO/libfeelime/tools/pack.py" \
  "$FEELIME_REPO/scripts/data/luna_pinyin.table.txt" \
  "$FEELIME_REPO/build/native/pinyin.fpy"

LIB_PATH="$FEELIME_REPO/build/native/libfeelime.so"
[ -f "$FEELIME_REPO/build/native/libfeelime.dylib" ] && LIB_PATH="$FEELIME_REPO/build/native/libfeelime.dylib"
FPY_PATH="$FEELIME_REPO/build/native/pinyin.fpy"
ZIRANMA_PRISM="$FEELIME_REPO/app/src/main/assets/engine-data/rime/ziranma_double_pinyin.prism.txt"
T9_PRISM="$FEELIME_REPO/app/src/main/assets/engine-data/rime/luna_pinyin.prism.txt"

echo "[2/5] Prepare independent open Chinese docs (non-Nova) -> M0 splits"
python3 - <<PY
import json, os
from pathlib import Path
from datasets import load_dataset

out_docs = Path("$WORK_DIR/raw_docs.jsonl")
if not out_docs.is_file():
    ds = load_dataset("wikimedia/wikipedia", "20231101.zh", split="train", streaming=True)
    with open(out_docs, "w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
            if i >= 6000:
                break
            f.write(json.dumps({"doc_id": f"wiki-{i:06d}", "text": row.get("text", "")}, ensure_ascii=False) + "\n")
    print(f"[Docs] wrote 6000 docs -> {out_docs}", flush=True)
os._exit(0)
PY

python3 pipelines/p1-context-lm/prepare_corpus.py \
  --input-jsonl "$WORK_DIR/raw_docs.jsonl" \
  --source-name "wikimedia-wikipedia-20231101-zh" \
  --license "CC-BY-SA-4.0" \
  --out-dir "$WORK_DIR/m0-raw" \
  --layouts full_pinyin ziranma_shuangpin t9

echo "[3/5] Replay train / dev / blind_test through real libfeelime"
mkdir -p "$WORK_DIR/m0-replayed"
for SP in train dev blind_test; do
  python3 pipelines/p1-context-lm/replay_libfeelime.py \
    --lib "$LIB_PATH" \
    --fpy "$FPY_PATH" \
    --ziranma-prism "$ZIRANMA_PRISM" \
    --t9-prism "$T9_PRISM" \
    --in-jsonl "$WORK_DIR/m0-raw/${SP}.jsonl" \
    --out-jsonl "$WORK_DIR/m0-replayed/${SP}.jsonl" \
    --max-candidates 24 \
    --summary-json "$WORK_DIR/m0-replayed/${SP}-summary.json"
done

echo "[4/5] Run zero-shot ELECTRA-small RTD baseline (M1 anchor)"
PYTHONUNBUFFERED=1 python3 pipelines/p1-context-lm/eval_electra_zeroshot.py \
  --model hfl/chinese-electra-180g-small-discriminator \
  --eval-jsonl "$WORK_DIR/m0-replayed/dev.jsonl" \
  --max-candidates 24 \
  --out-json "$WORK_DIR/m1-out/electra-zeroshot-dev.json"

echo "[5/5] Fine-tune M1 ELECTRA-small RTD Reranker & export Gather+MatMul INT8 ONNX"
PYTHONUNBUFFERED=1 python3 pipelines/p1-context-lm/train_m1_reranker.py \
  --base-model hfl/chinese-electra-180g-small-discriminator \
  --train-jsonl "$WORK_DIR/m0-replayed/train.jsonl" \
  --dev-jsonl "$WORK_DIR/m0-replayed/dev.jsonl" \
  --out-dir "$WORK_DIR/m1-out" \
  --max-candidates 24 \
  --epochs 3

echo "[DONE] Outputs in $WORK_DIR/m1-out"
