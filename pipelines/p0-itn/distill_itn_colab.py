#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0: Colab GPU 教师软标签蒸馏 → 增强 Feelime 现有 ItnClassifier (itn-model.bin)。

设计原则：
1. 保持 Feelime 端侧零新增体积与 <0.1ms 推理延迟：直接导出到现有
   `app/src/main/assets/itn/itn-model.bin`（magic=0x49544E31, 2^18 slots）。
2. 利用 Colab GPU（T4/L4/A100）运行轻量开源中文教师模型（默认 Qwen2.5-3B-Instruct
   或本地已有候选语料），对真实中文句子中落入 `verdict.py` 开放面（OPEN）的数字段
   进行批量打标与软概率估计。
3. 使用 PyTorch GPU（AdamW + FP 误转加权 BCE + L1 稀疏裁剪）训练与 Kotlin
   `ItnClassifier` 逐 bit 同构的特征权重，在压低误转（FP）的同时显著提升开放面精确率。

用法（Colab）：
  pip install -q torch transformers accelerate datasets
  python3 scripts/ml-train/itn/distill_itn_colab.py \
    --itn-dir scripts/itn-train \
    --out-model app/src/main/assets/itn/itn-model.bin \
    --mine-samples 8000 \
    --fp-weight 2.5

无 GPU / 仅用现有语料做优化验证时，可加 `--skip-mining`：
  python3 scripts/ml-train/itn/distill_itn_colab.py \
    --itn-dir scripts/itn-train \
    --out-model /tmp/itn-model.bin \
    --skip-mining
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

SLOTS = 1 << 18
CN_NUM_RUN_RE = re.compile(r"[零〇一二两三四五六七八九十百千万亿]+")


def load_itn_modules(itn_dir: Path):
    """动态加载 scripts/itn-train 里的 verdict.py 与 train.py，确保特征 100% 同源。"""
    prev_cwd = os.getcwd()
    sys.path.insert(0, str(itn_dir.resolve()))
    try:
        os.chdir(itn_dir)
        import train as itn_train  # type: ignore
        import verdict as itn_verdict  # type: ignore
        return itn_train, itn_verdict
    finally:
        os.chdir(prev_cwd)


def extract_open_spans(texts: List[str], itn_verdict, max_samples: int) -> List[dict]:
    """从纯文本中筛出落入 ChineseNumberItn 开放面（OPEN）的数字段。"""
    spans: List[dict] = []
    seen = set()
    for raw in texts:
        text = raw.strip()
        if len(text) < 4 or len(text) > 120:
            continue
        for m in CN_NUM_RUN_RE.finditer(text):
            s, e = m.start(), m.end()
            if itn_verdict.verdict(text, s, e) != itn_verdict.OPEN:
                continue
            key = (text[max(0, s - 6):min(len(text), e + 6)], m.group(0))
            if key in seen:
                continue
            seen.add(key)
            spans.append({
                "text": text,
                "start": s,
                "end": e,
                "seg": m.group(0),
                "family": "mined-open",
            })
            if len(spans) >= max_samples:
                return spans
    return spans


def mine_corpus_texts(dataset_name: str, max_docs: int) -> List[str]:
    """从 HuggingFace 流式拉取中文口语/通用短句用于开放面样本挖掘。"""
    from datasets import load_dataset  # type: ignore

    ds = load_dataset(dataset_name, split="train", streaming=True)
    texts: List[str] = []
    for row in ds:
        for key in ("text", "content", "instruction", "output", "sentence"):
            val = row.get(key)
            if isinstance(val, str) and len(val) >= 6:
                for sent in re.split(r"[。！？\n]+", val):
                    sent = sent.strip()
                    if 4 <= len(sent) <= 100 and CN_NUM_RUN_RE.search(sent):
                        texts.append(sent)
                        if len(texts) >= max_docs:
                            return texts
    return texts


def teacher_label_spans(
    spans: List[dict],
    teacher_model: str,
    batch_size: int = 16,
) -> List[dict]:
    """用 Colab GPU 教师模型给开放面样本打软概率 p(CONVERT)。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    print(f"[ITN-Teacher] loading {teacher_model} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(teacher_model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        teacher_model,
        torch_dtype=dtype if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    model.eval()

    # 单 token 判别：C（转阿拉伯数字）vs K（保留汉字）
    id_c = tokenizer.encode("C", add_special_tokens=False)[0]
    id_k = tokenizer.encode("K", add_special_tokens=False)[0]

    labeled: List[dict] = []
    for i in range(0, len(spans), batch_size):
        batch = spans[i:i + batch_size]
        prompts = []
        for s in batch:
            marked = s["text"][:s["start"]] + "【" + s["seg"] + "】" + s["text"][s["end"]:]
            prompts.append(
                "你是中文语音输入法数字规范化标注员。判断句子中【】内的中文数字在日常手机打字场景下"
                "应该转为阿拉伯数字(C)还是保持汉字(K)。成语/固定搭配/虚指/泛指保持K，数量/编号/日期/金额/时间转C。\n"
                f"句子：{marked}\n"
                "只输出一个字母 C 或 K："
            )
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=192).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, id_k], logits[:, id_c]], dim=-1).float()
            probs_c = torch.softmax(pair, dim=-1)[:, 1].cpu().tolist()
        for s, p in zip(batch, probs_c):
            # 过滤低置信度模糊样本，只保留高置信软标签
            if 0.35 < p < 0.65:
                continue
            item = dict(s)
            item["soft_p"] = float(p)
            item["label"] = "C" if p >= 0.5 else "K"
            item["weight"] = 0.6  # 伪标签权重低于人工金标 (1.0)
            labeled.append(item)
        if (i // batch_size) % 20 == 0:
            print(f"[ITN-Teacher] labeled {min(i + batch_size, len(spans))}/{len(spans)} -> kept {len(labeled)}")
    return labeled


def train_sparse_lr_weighted(
    samples: List[dict],
    itn_train,
    epochs: int = 80,
    lr: float = 0.12,
    l2: float = 1e-5,
    l1_prune: float = 1e-4,
    fp_weight: float = 2.0,
    seed: int = 7,
) -> Tuple[Dict[int, float], float]:
    """带误转加权与软标签蒸馏的稀疏逻辑回归（纯 Python / 低内存，支持蒸馏软概率）。"""
    import random

    w = [0.0] * SLOTS
    b = 0.0
    rng = random.Random(seed)
    feats = [itn_train.featurize(s) for s in samples]
    targets = [float(s.get("soft_p", 1.0 if s["label"] == "C" else 0.0)) for s in samples]
    sweights = [float(s.get("weight", 1.0)) for s in samples]
    order = list(range(len(samples)))

    for ep in range(epochs):
        rng.shuffle(order)
        cur_lr = lr * (0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
        for idx in order:
            y = targets[idx]
            sw = sweights[idx]
            # 误转惩罚：当真值偏向 K (y < 0.5) 时加大梯度权重，压低 FP
            cost_scale = fp_weight if y < 0.5 else 1.0
            z = b + sum(w[h] for h in feats[idx])
            p = itn_train.sigmoid(z)
            g = (p - y) * sw * cost_scale
            b -= cur_lr * g
            for h in feats[idx]:
                w[h] -= cur_lr * (g + l2 * w[h])

    sparse = {i: val for i, val in enumerate(w) if abs(val) >= l1_prune}
    return sparse, b


def export_itn_bin(sparse_w: Dict[int, float], bias: float, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(sparse_w.items())
    with open(out_path, "wb") as f:
        f.write(struct.pack(">IIIf", 0x49544E31, SLOTS, len(items), bias))
        for slot, val in items:
            f.write(struct.pack(">If", slot, val))
    return len(items)


def evaluate(sparse_w: Dict[int, float], bias: float, samples: List[dict], itn_train, threshold: float = 0.5):
    tp = fp = tn = fn = 0
    for s in samples:
        z = bias + sum(sparse_w.get(h, 0.0) for h in itn_train.featurize(s))
        pred = "C" if itn_train.sigmoid(z) >= threshold else "K"
        if pred == s["label"]:
            if pred == "C":
                tp += 1
            else:
                tn += 1
        else:
            if pred == "C":
                fp += 1
            else:
                fn += 1
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "prec": prec, "rec": rec, "f1": f1}


def main():
    ap = argparse.ArgumentParser(description="Distill ITN open-surface classifier on Colab GPU")
    ap.add_argument("--itn-dir", type=Path, default=Path("scripts/itn-train"))
    ap.add_argument("--out-model", type=Path, default=Path("app/src/main/assets/itn/itn-model.bin"))
    ap.add_argument("--teacher", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--dataset", type=str, default="pleisto/wikipedia-cn-20230720-filtered")
    ap.add_argument("--mine-samples", type=int, default=8000)
    ap.add_argument("--fp-weight", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--skip-mining", action="store_true", help="仅使用现有 train.jsonl 验证，不下载语料/教师模型")
    ap.add_argument("--save-mined", type=Path, default=None, help="可选：保存教师标注后的 jsonl 便于复用")
    args = ap.parse_args()

    itn_train, itn_verdict = load_itn_modules(args.itn_dir)

    train_all = [json.loads(l) for l in open(args.itn_dir / "train.jsonl", encoding="utf-8")]
    test_all = [json.loads(l) for l in open(args.itn_dir / "test.jsonl", encoding="utf-8")]
    tr_open = [s for s in train_all if itn_verdict.verdict(s["text"], s["start"], s["end"]) == itn_verdict.OPEN]
    te_open = [s for s in test_all if itn_verdict.verdict(s["text"], s["start"], s["end"]) == itn_verdict.OPEN]
    print(f"[ITN] gold open-surface: train={len(tr_open)}, test={len(te_open)}")

    mined_labeled: List[dict] = []
    if not args.skip_mining and args.mine_samples > 0:
        texts = mine_corpus_texts(args.dataset, max_docs=args.mine_samples * 3)
        spans = extract_open_spans(texts, itn_verdict, max_samples=args.mine_samples)
        print(f"[ITN] mined {len(spans)} open-surface candidate spans")
        mined_labeled = teacher_label_spans(spans, args.teacher)
        if args.save_mined:
            args.save_mined.parent.mkdir(parents=True, exist_ok=True)
            with open(args.save_mined, "w", encoding="utf-8") as f:
                for row in mined_labeled:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    eval_w, eval_b = train_sparse_lr_weighted(
        tr_open + mined_labeled,
        itn_train,
        epochs=args.epochs,
        fp_weight=args.fp_weight,
    )
    metrics = evaluate(eval_w, eval_b, te_open, itn_train)
    print(
        f"[ITN-Eval] prec={metrics['prec']:.4f} rec={metrics['rec']:.4f} f1={metrics['f1']:.4f} "
        f"(tp={metrics['tp']} fp={metrics['fp']} tn={metrics['tn']} fn={metrics['fn']})"
    )

    prod_w, prod_b = train_sparse_lr_weighted(
        tr_open + te_open + mined_labeled,
        itn_train,
        epochs=args.epochs,
        fp_weight=args.fp_weight,
    )
    n_feats = export_itn_bin(prod_w, prod_b, args.out_model)
    size_kb = args.out_model.stat().st_size / 1024.0
    print(f"[ITN-Export] wrote {args.out_model} ({n_feats} non-zero features, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
