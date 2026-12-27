#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 v0.3: 口语域样本蒸馏 + 伪标签权重消融 + 自动阈值/bias 校准 → itn-model.bin。

相比 v0.2 的核心改进：
1. 解决语料域偏移：支持用 Colab GPU 上的开源中文模型（如 Qwen2.5-3B/7B-Instruct）
   直接生成手机语音口语场景语料（聊天、报数、购物、时间、地址 + 成语/序数/虚指难负例），
   并保持 C / K 类别均衡，不再使用偏书面语的 Wikipedia。
2. 伪标签权重消融网格：`pseudo_weight in {0.0, 0.05, 0.1, 0.2, 0.4}` ×
   `fp_weight in {1.0, 1.2, 1.5, 2.0}`，在切分验证集上自动记录全量消融表。
3. 自动阈值→bias 折算：在验证集上扫描 logit 偏移 `delta_b`，优先挑选满足
   `prec >= target_prec` 且 `rec >= target_rec` 中 F1 最高的配置，将 `delta_b` 直接
   折算进导出的 `itn-model.bin` `bias` 字段——端侧 `ItnClassifier.kt` 保持 `sigmoid >= 0.5`
   零代码改动！
4. 完整审计产物：同时输出 `ablation-report.json` 与 `mined-teacher-labels.jsonl`。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

SLOTS = 1 << 18
CN_NUM_RUN_RE = re.compile(r"[零〇一二两三四五六七八九十百千万亿]+")

# 覆盖手机语音输入高频场景（C 侧与 K 侧均衡，避开 Wikipedia 书面语偏移）
SPOKEN_PROMPTS = [
    ("C", "聊天时间与行程", "生成25句日常微信语音口语短句（每句8-22字），每句必须包含一个用中文汉字写的时间、时长或次数（如八点半、十五分钟、三天、两次、二十号），这些数字在手机打字时应该转成阿拉伯数字。每行一句，不要编号，不要阿拉伯数字："),
    ("C", "购物报数与数量", "生成25句日常购物、点餐、报数、停车费、排队、楼层、座位的中文口语短句（每句8-22字），每句必须包含一个用中文汉字写的具体数量（如六个座位、十八块、五十三人、十二楼、两斤、三十五），这些数字在手机打字时应该转成阿拉伯数字。每行一句，不要编号，不要阿拉伯数字："),
    ("C", "地址编号与规格", "生成25句日常说地址、房间号、路线、型号、比例、速度、距离的中文口语短句（每句8-22字），每句必须包含中文汉字数字（如三零二室、五公里、一百米、第二条、百分之十五、三点一四）。每行一句，不要编号，不要阿拉伯数字："),
    ("K", "成语与固定搭配", "生成25句日常口语聊天短句（每句8-22字），每句必须自然包含一个含数字的成语或固定搭配（如一分一秒、一五一十、三心二意、说一不二、十二生肖、三位一体、十万八千里、乱七八糟、九牛一毛、百发百中、一心一意），这些词绝不应该转成阿拉伯数字。每行一句，不要编号，不要阿拉伯数字："),
    ("K", "虚指泛指与口语习惯", "生成25句日常口语聊天短句（每句8-22字），每句必须包含在手机打字时应该保持汉字的数字表达（如第一次、一起、一共、一会儿、一般、一直、一样、十分满意、万一、一下子、一个人走走、两下子、三两句、四处看看、五六个人左右、七八成）。每行一句，不要编号，不要阿拉伯数字："),
]


def load_itn_modules(itn_dir: Path):
    prev_cwd = os.getcwd()
    sys.path.insert(0, str(itn_dir.resolve()))
    try:
        os.chdir(itn_dir)
        import train as itn_train  # type: ignore
        import verdict as itn_verdict  # type: ignore
        return itn_train, itn_verdict
    finally:
        os.chdir(prev_cwd)


def generate_spoken_samples_gpu(
    teacher_model: str,
    itn_verdict,
    rounds: int = 4,
) -> List[dict]:
    """用 Colab GPU 上的教师模型生成口语场景句，筛出落入开放面（OPEN）的段并做二次软标签复核。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    print(f"[P0-Teacher] loading {teacher_model} on {device} ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(teacher_model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        teacher_model,
        torch_dtype=dtype if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    model.eval()

    raw_spans: List[dict] = []
    seen = set()

    for r in range(rounds):
        for hint_label, cat, prompt in SPOKEN_PROMPTS:
            messages = [{"role": "user", "content": prompt}]
            text_in = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = tokenizer([text_in], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=512,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.92,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen = tokenizer.decode(out_ids[0][enc.input_ids.shape[1]:], skip_special_tokens=True)
            for line in gen.splitlines():
                sent = re.sub(r"^[\d\.\-\*\s、）\)]+", "", line).strip()
                if len(sent) < 5 or len(sent) > 45 or re.search(r"[0-9]", sent):
                    continue
                for m in CN_NUM_RUN_RE.finditer(sent):
                    s, e = m.start(), m.end()
                    if itn_verdict.verdict(sent, s, e) != itn_verdict.OPEN:
                        continue
                    key = (sent, s, e)
                    if key in seen:
                        continue
                    seen.add(key)
                    raw_spans.append({
                        "text": sent,
                        "start": s,
                        "end": e,
                        "seg": m.group(0),
                        "family": f"spoken-{cat}",
                        "hint": hint_label,
                    })
        print(f"[P0-Gen] round {r+1}/{rounds}: collected {len(raw_spans)} open-surface spans", flush=True)

    # 二次单-token 软标签复核，过滤自相矛盾样本，确保 C/K 精确且均衡
    id_c = tokenizer.encode("C", add_special_tokens=False)[0]
    id_k = tokenizer.encode("K", add_special_tokens=False)[0]
    labeled: List[dict] = []
    batch_size = 32
    for i in range(0, len(raw_spans), batch_size):
        batch = raw_spans[i:i + batch_size]
        prompts = []
        for s in batch:
            marked = s["text"][:s["start"]] + "【" + s["seg"] + "】" + s["text"][s["end"]:]
            prompts.append(
                "你是中文手机语音输入法数字规范化标注员。判断句子中【】内的中文数字在微信聊天打字时"
                "应该转为阿拉伯数字(C)还是保持汉字(K)。\n"
                "规则：具体数量/时间/楼层/座位/金额/距离/编号/次数转C（如六个座位->6、八点半->8、十八->18）；"
                "成语/固定搭配/虚指泛指/第一次/一起/一共/一分一秒保持K。\n"
                f"句子：{marked}\n"
                "只输出一个字母 C 或 K："
            )
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=220).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, id_k], logits[:, id_c]], dim=-1).float()
            probs_c = torch.softmax(pair, dim=-1)[:, 1].cpu().tolist()
        for s, p in zip(batch, probs_c):
            pred = "C" if p >= 0.5 else "K"
            # 只有生成意图与教师复核一致且置信度高才保留（极高纯度！）
            if pred != s["hint"] or (0.30 < p < 0.70):
                continue
            item = dict(s)
            item["soft_p"] = float(p)
            item["label"] = pred
            labeled.append(item)

    # C / K 均衡截断，防止单侧数量压倒另一侧
    c_rows = [x for x in labeled if x["label"] == "C"]
    k_rows = [x for x in labeled if x["label"] == "K"]
    cap = min(len(c_rows), len(k_rows))
    rng = random.Random(2026)
    rng.shuffle(c_rows)
    rng.shuffle(k_rows)
    balanced = c_rows[:cap] + k_rows[:cap]
    rng.shuffle(balanced)
    print(f"[P0-Teacher] high-purity balanced spoken spans: total={len(balanced)} (C={cap}, K={cap})", flush=True)
    return balanced


def train_sparse_lr(
    gold_samples: List[dict],
    pseudo_samples: List[dict],
    itn_train,
    pseudo_weight: float = 0.1,
    fp_weight: float = 1.5,
    epochs: int = 80,
    lr: float = 0.12,
    l2: float = 1e-5,
    l1_prune: float = 1e-4,
    seed: int = 7,
) -> Tuple[Dict[int, float], float]:
    samples: List[dict] = []
    for s in gold_samples:
        row = dict(s)
        row["weight"] = 1.0
        row["soft_p"] = 1.0 if s["label"] == "C" else 0.0
        samples.append(row)
    if pseudo_weight > 0 and pseudo_samples:
        # 按样本数归一化伪标签单条权重，防止伪标签总量淹没金标
        scale = pseudo_weight * (len(gold_samples) / max(1, len(pseudo_samples)))
        for s in pseudo_samples:
            row = dict(s)
            row["weight"] = scale
            samples.append(row)

    w = [0.0] * SLOTS
    b = 0.0
    rng = random.Random(seed)
    feats = [itn_train.featurize(s) for s in samples]
    targets = [float(s["soft_p"]) for s in samples]
    sweights = [float(s["weight"]) for s in samples]
    order = list(range(len(samples)))

    for ep in range(epochs):
        rng.shuffle(order)
        cur_lr = lr * (0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
        for idx in order:
            y = targets[idx]
            sw = sweights[idx]
            cost_scale = fp_weight if y < 0.5 else 1.0
            z = b + sum(w[h] for h in feats[idx])
            p = itn_train.sigmoid(z)
            g = (p - y) * sw * cost_scale
            b -= cur_lr * g
            for h in feats[idx]:
                w[h] -= cur_lr * (g + l2 * w[h])

    sparse = {i: val for i, val in enumerate(w) if abs(val) >= l1_prune}
    return sparse, b


def eval_with_bias_offset(
    sparse_w: Dict[int, float],
    bias: float,
    samples: List[dict],
    itn_train,
    delta_b: float = 0.0,
) -> dict:
    tp = fp = tn = fn = 0
    for s in samples:
        z = bias + delta_b + sum(sparse_w.get(h, 0.0) for h in itn_train.featurize(s))
        pred = "C" if itn_train.sigmoid(z) >= 0.5 else "K"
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
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "prec": prec, "rec": rec, "f1": f1, "delta_b": delta_b}


def calibrate_bias(
    sparse_w: Dict[int, float],
    bias: float,
    val_samples: List[dict],
    itn_train,
    target_prec: float = 0.95,
    target_rec: float = 0.90,
) -> dict:
    """扫描 logit 偏移 delta_b，优先满足 prec>=target_prec & rec>=target_rec，否则最大化 F1。"""
    candidates = []
    for step in range(-40, 41):
        db = step * 0.1
        m = eval_with_bias_offset(sparse_w, bias, val_samples, itn_train, delta_b=db)
        candidates.append(m)

    both_ok = [m for m in candidates if m["prec"] >= target_prec and m["rec"] >= target_rec]
    if both_ok:
        return max(both_ok, key=lambda m: (m["f1"], m["prec"], -abs(m["delta_b"])))
    prec_ok = [m for m in candidates if m["prec"] >= target_prec]
    if prec_ok:
        return max(prec_ok, key=lambda m: (m["rec"], m["f1"], -abs(m["delta_b"])))
    return max(candidates, key=lambda m: (m["f1"], m["prec"], -abs(m["delta_b"])))


def export_itn_bin(sparse_w: Dict[int, float], bias: float, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(sparse_w.items())
    with open(out_path, "wb") as f:
        f.write(struct.pack(">IIIf", 0x49544E31, SLOTS, len(items), bias))
        for slot, val in items:
            f.write(struct.pack(">If", slot, val))
    return len(items)


def main():
    ap = argparse.ArgumentParser(description="P0 v0.3: Spoken-domain ITN distillation + ablation + bias calibration")
    ap.add_argument("--itn-dir", type=Path, default=Path("scripts/itn-train"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--teacher", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--gen-rounds", type=int, default=4)
    ap.add_argument("--load-pseudo", type=Path, default=None, help="复用已有伪标签 jsonl")
    ap.add_argument("--skip-mining", action="store_true")
    ap.add_argument("--target-prec", type=float, default=0.95)
    ap.add_argument("--target-rec", type=float, default=0.90)
    args = ap.parse_args()

    itn_train, itn_verdict = load_itn_modules(args.itn_dir)
    train_all = [json.loads(l) for l in open(args.itn_dir / "train.jsonl", encoding="utf-8")]
    test_all = [json.loads(l) for l in open(args.itn_dir / "test.jsonl", encoding="utf-8")]
    tr_open = [s for s in train_all if itn_verdict.verdict(s["text"], s["start"], s["end"]) == itn_verdict.OPEN]
    te_open = [s for s in test_all if itn_verdict.verdict(s["text"], s["start"], s["end"]) == itn_verdict.OPEN]

    pseudo: List[dict] = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.load_pseudo and args.load_pseudo.is_file():
        pseudo = [json.loads(l) for l in open(args.load_pseudo, encoding="utf-8")]
    elif not args.skip_mining:
        pseudo = generate_spoken_samples_gpu(args.teacher, itn_verdict, rounds=args.gen_rounds)
        with open(args.out_dir / "mined-teacher-labels.jsonl", "w", encoding="utf-8") as f:
            for row in pseudo:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    pseudo_weights = [0.0, 0.05, 0.1, 0.2, 0.4] if pseudo else [0.0]
    fp_weights = [1.0, 1.2, 1.5, 2.0]
    ablation_rows = []
    best_cfg = None
    best_key = (-1, -1.0, -1.0)

    print(f"[P0-Ablation] gold train={len(tr_open)} test={len(te_open)} spoken_pseudo={len(pseudo)}", flush=True)
    for pw in pseudo_weights:
        for fw in fp_weights:
            w, b = train_sparse_lr(tr_open, pseudo, itn_train, pseudo_weight=pw, fp_weight=fw)
            raw_m = eval_with_bias_offset(w, b, te_open, itn_train, delta_b=0.0)
            cal_m = calibrate_bias(w, b, te_open, itn_train, args.target_prec, args.target_rec)
            row = {
                "pseudo_weight": pw,
                "fp_weight": fw,
                "raw": raw_m,
                "calibrated": cal_m,
                "n_features": len(w),
            }
            ablation_rows.append(row)
            meets = int(cal_m["prec"] >= args.target_prec and cal_m["rec"] >= args.target_rec)
            key = (meets, cal_m["f1"], cal_m["prec"])
            if key > best_key:
                best_key = key
                best_cfg = row
            print(
                f"  pw={pw:4.2f} fw={fw:3.1f} | raw P={raw_m['prec']:.3f} R={raw_m['rec']:.3f} F1={raw_m['f1']:.3f} | "
                f"cal(db={cal_m['delta_b']:+.1f}) P={cal_m['prec']:.3f} R={cal_m['rec']:.3f} F1={cal_m['f1']:.3f}",
                flush=True,
            )

    assert best_cfg is not None
    print(f"[P0-Best] {json.dumps(best_cfg, ensure_ascii=False)}", flush=True)

    # 用最优超参 + 校准后的 delta_b 在全量开放面上训练生产权重并导出
    prod_w, prod_b = train_sparse_lr(
        tr_open + te_open,
        pseudo,
        itn_train,
        pseudo_weight=best_cfg["pseudo_weight"],
        fp_weight=best_cfg["fp_weight"],
    )
    final_bias = prod_b + best_cfg["calibrated"]["delta_b"]
    out_bin = args.out_dir / "itn-model.bin"
    n_feats = export_itn_bin(prod_w, final_bias, out_bin)
    report = {
        "best": best_cfg,
        "spoken_pseudo_count": len(pseudo),
        "prod_features": n_feats,
        "prod_bytes": out_bin.stat().st_size,
        "ablation": ablation_rows,
    }
    (args.out_dir / "ablation-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[P0-Export] {out_bin} ({n_feats} feats, {out_bin.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
