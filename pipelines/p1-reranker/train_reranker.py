#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1: 在 Google Colab GPU 上训练对齐 Feelime 默认词库的 Tiny Char-GPT 候选重排模型。

两阶段训练：
  Stage 1（通用中文上下文 LM 预训练）：
    流式读取 HuggingFace 中文对话/通用语料（默认支持多源回退或本地 txt），
    在 64-char 滑动窗口上做因果语言模型训练（bf16/fp16 混合精度）。
  Stage 2（Rime 同音混淆对 Contrastive Ranking 微调）：
    解析 `scripts/data/luna_pinyin.table.txt`，构建 `pinyin_code -> [同音词列表]`，
    在真实句子中定位默认词库中的词，构造同音负样本候选，联合优化：
      L = L_lm + lambda_rank * MarginRankingLoss(score_pos, score_neg)
    让模型专门针对全拼/双拼的同音词消歧能力大幅增强。

用法（Colab L4/A100）：
  python3 scripts/ml-train/reranker/train_reranker.py \
    --vocab work/reranker/vocab.txt \
    --table scripts/data/luna_pinyin.table.txt \
    --output-dir work/reranker/ckpt \
    --max-steps 8000 \
    --rank-steps 1500
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import RerankerConfig, TinyCharGPT

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


def load_vocab(path: Path) -> Tuple[List[str], Dict[str, int]]:
    tokens = [line.rstrip("\r\n") for line in open(path, encoding="utf-8")]
    tok2id = {t: i for i, t in enumerate(tokens)}
    return tokens, tok2id


def encode_text(text: str, tok2id: Dict[str, int], max_len: int) -> List[int]:
    ids = [BOS_ID]
    for ch in text:
        ids.append(tok2id.get(ch, UNK_ID))
        if len(ids) >= max_len - 1:
            break
    ids.append(EOS_ID)
    return ids


def load_rime_homophones(table_path: Path, min_freq: int = 50, max_per_code: int = 8) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """解析 luna_pinyin.table.txt，返回 (code -> 高频同音词表, word -> code)。"""
    code_to_words: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
    word_to_code: Dict[str, str] = {}

    with open(table_path, "r", encoding="utf-8") as f:
        for raw in f:
            if not raw or raw.startswith("#"):
                continue
            parts = raw.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            word, code = parts[0], parts[1]
            if len(word) < 2 or len(word) > 6:
                continue
            try:
                freq = int(parts[2])
            except ValueError:
                continue
            if freq < min_freq:
                continue
            code_to_words[code].append((word, freq))
            if word not in word_to_code:
                word_to_code[word] = code

    homophones: Dict[str, List[str]] = {}
    for code, items in code_to_words.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda x: -x[1])
        words = []
        seen = set()
        for w, _ in items:
            if w not in seen:
                seen.add(w)
                words.append(w)
            if len(words) >= max_per_code:
                break
        if len(words) >= 2:
            homophones[code] = words
    return homophones, word_to_code


def collect_sentences(
    local_corpus: Path | None,
    hf_dataset: str | None,
    max_sentences: int,
    table_path: Path,
) -> List[str]:
    """收集训练句子：优先本地 txt，其次 HuggingFace 流式语料，离线时自动回退词库短语合成。"""
    sents: List[str] = []
    split_re = re.compile(r"[。！？\n]+")

    if local_corpus and local_corpus.is_file():
        print(f"[Data] reading local corpus: {local_corpus}")
        with open(local_corpus, "r", encoding="utf-8") as f:
            for line in f:
                for seg in split_re.split(line):
                    seg = seg.strip()
                    if 6 <= len(seg) <= 60:
                        sents.append(seg)
                        if len(sents) >= max_sentences:
                            return sents

    if hf_dataset and len(sents) < max_sentences:
        try:
            from datasets import load_dataset  # type: ignore

            print(f"[Data] streaming HuggingFace dataset: {hf_dataset}")
            ds = load_dataset(hf_dataset, split="train", streaming=True)
            for row in ds:
                for key in ("text", "content", "output", "instruction", "sentence", "conversations"):
                    val = row.get(key)
                    if isinstance(val, str):
                        for seg in split_re.split(val):
                            seg = seg.strip()
                            if 6 <= len(seg) <= 60:
                                sents.append(seg)
                                if len(sents) >= max_sentences:
                                    return sents
        except Exception as exc:
            print(f"[Data] HuggingFace load failed ({exc}), falling back to lexicon-synthetic sentences")

    if not sents:
        print("[Data] generating synthetic warmup sentences from luna_pinyin.table.txt")
        words: List[str] = []
        with open(table_path, "r", encoding="utf-8") as f:
            for raw in f:
                if raw.startswith("#"):
                    continue
                parts = raw.rstrip("\r\n").split("\t")
                if len(parts) >= 3 and 2 <= len(parts[0]) <= 4:
                    words.append(parts[0])
                if len(words) >= 20000:
                    break
        rng = random.Random(42)
        for _ in range(min(max_sentences, 10000)):
            k = rng.randint(3, 6)
            sents.append("".join(rng.choices(words, k=k)))
    return sents


class LMDataset(Dataset):
    def __init__(self, sentences: List[str], tok2id: Dict[str, int], max_len: int):
        self.samples = [encode_text(s, tok2id, max_len) for s in sentences]
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> List[int]:
        return self.samples[idx]


def collate_lm(batch: List[List[int]]) -> torch.Tensor:
    max_l = max(len(x) for x in batch)
    out = torch.full((len(batch), max_l), PAD_ID, dtype=torch.long)
    for i, seq in enumerate(batch):
        out[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
    return out


def build_ranking_pairs(
    sentences: List[str],
    homophones: Dict[str, List[str]],
    word_to_code: Dict[str, str],
    max_pairs: int = 30000,
) -> List[Tuple[str, str, str]]:
    """构造 (prefix_context, pos_candidate, neg_homophone_candidate) 三元组。"""
    pairs: List[Tuple[str, str, str]] = []
    rng = random.Random(7)
    for sent in sentences:
        n = len(sent)
        if n < 6:
            continue
        # 从句中扫描 2-4 字词，命中默认词库且存在同音竞争词时构造正负样本
        for start in range(2, n - 2):
            matched = False
            for length in (4, 3, 2):
                end = start + length
                if end > n:
                    continue
                w = sent[start:end]
                code = word_to_code.get(w)
                if code and code in homophones:
                    negs = [c for c in homophones[code] if c != w]
                    if negs:
                        prefix = sent[max(0, start - 24):start]
                        pairs.append((prefix, w, rng.choice(negs)))
                        matched = True
                        break
            if matched and len(pairs) >= max_pairs:
                return pairs
    return pairs


def score_candidate_batch(
    model: TinyCharGPT,
    prefixes: List[str],
    cands: List[str],
    tok2id: Dict[str, int],
    max_len: int,
    device: torch.device,
) -> torch.Tensor:
    """计算每个候选词在给定上下文后的长度归一化对数概率均值。"""
    seqs: List[List[int]] = []
    cand_starts: List[int] = []
    cand_lens: List[int] = []
    for pref, cand in zip(prefixes, cands):
        p_ids = [BOS_ID] + [tok2id.get(ch, UNK_ID) for ch in pref[-(max_len - len(cand) - 2):]]
        c_ids = [tok2id.get(ch, UNK_ID) for ch in cand]
        seqs.append(p_ids + c_ids)
        cand_starts.append(len(p_ids))
        cand_lens.append(len(c_ids))

    max_l = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), max_l), PAD_ID, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        inp[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)

    logits = model(inp)  # [B, T, V]
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    scores = []
    for i, (st, clen) in enumerate(zip(cand_starts, cand_lens)):
        # 预测位置 st..st+clen-1 对应 log_probs 下标 st-1..st+clen-2
        tgt = inp[i, st:st + clen]
        lp = log_probs[i, st - 1:st + clen - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        scores.append(lp.mean())
    return torch.stack(scores)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Feelime Tiny Char-GPT Reranker on Colab GPU")
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--table", type=Path, default=Path("scripts/data/luna_pinyin.table.txt"))
    ap.add_argument("--homophones-json", type=Path, default=None)
    ap.add_argument("--local-corpus", type=Path, default=None)
    ap.add_argument("--hf-dataset", type=str, default="pleisto/wikipedia-cn-20230720-filtered")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-sentences", type=int, default=200000)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--max-seq-len", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--rank-steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=6e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[Train] device={device} amp={use_amp} dtype={amp_dtype}")

    tokens, tok2id = load_vocab(args.vocab)
    cfg = RerankerConfig(
        vocab_size=len(tokens),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=args.max_seq_len,
    )
    model = TinyCharGPT(cfg).to(device)
    print(f"[Model] TinyCharGPT params={model.num_parameters() / 1e6:.2f}M (cfg={cfg.to_dict()})")

    sentences = collect_sentences(args.local_corpus, args.hf_dataset, args.max_sentences, args.table)
    random.Random(7).shuffle(sentences)
    val_n = max(200, min(2000, len(sentences) // 20))
    val_sents, train_sents = sentences[:val_n], sentences[val_n:]
    print(f"[Data] train={len(train_sents)} val={len(val_sents)}")

    train_loader = DataLoader(
        LMDataset(train_sents, tok2id, cfg.max_seq_len),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_lm,
        drop_last=True,
    )
    val_loader = DataLoader(
        LMDataset(val_sents, tok2id, cfg.max_seq_len),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_lm,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    step = 0
    t0 = time.time()

    # ---------------- Stage 1: Causal LM Pretraining ----------------
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            if step >= args.max_steps:
                break
            batch = batch.to(device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(inp)
                loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), tgt.reshape(-1), ignore_index=PAD_ID)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step % 200 == 0 or step == 1:
                print(f"[Stage1] ep={epoch} step={step}/{args.max_steps} loss={loss.item():.4f} elapsed={time.time()-t0:.1f}s")

        # Validation
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                inp, tgt = batch[:, :-1], batch[:, 1:]
                logits = model(inp)
                val_loss_sum += F.cross_entropy(logits.reshape(-1, cfg.vocab_size), tgt.reshape(-1), ignore_index=PAD_ID).item()
                val_batches += 1
        val_loss = val_loss_sum / max(1, val_batches)
        ppl = math.exp(min(20.0, val_loss))
        print(f"[Stage1-Val] ep={epoch} val_loss={val_loss:.4f} ppl={ppl:.2f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"cfg": cfg.to_dict(), "state_dict": model.state_dict()}, args.output_dir / "best.pt")
        if step >= args.max_steps:
            break

    # ---------------- Stage 2: Rime Homophone Ranking Fine-tune ----------------
    if args.rank_steps > 0:
        if args.homophones_json and args.homophones_json.is_file():
            raw_h = json.loads(args.homophones_json.read_text(encoding="utf-8"))
            homophones = raw_h["homophones"]
            word_to_code = raw_h["word_to_code"]
        else:
            homophones, word_to_code = load_rime_homophones(args.table)
        pairs = build_ranking_pairs(train_sents, homophones, word_to_code, max_pairs=min(50000, args.rank_steps * 32))
        print(f"[Stage2] built {len(pairs)} Rime homophone ranking pairs from {len(homophones)} codes")
        if len(pairs) >= 64:
            rank_opt = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.2, weight_decay=0.01)
            margin_loss_fn = nn.MarginRankingLoss(margin=0.5)
            model.train()
            rstep = 0
            rng = random.Random(13)
            while rstep < args.rank_steps:
                batch_pairs = rng.sample(pairs, k=min(64, len(pairs)))
                prefs = [p[0] for p in batch_pairs]
                pos_c = [p[1] for p in batch_pairs]
                neg_c = [p[2] for p in batch_pairs]
                rank_opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    s_pos = score_candidate_batch(model, prefs, pos_c, tok2id, cfg.max_seq_len, device)
                    s_neg = score_candidate_batch(model, prefs, neg_c, tok2id, cfg.max_seq_len, device)
                    target = torch.ones_like(s_pos)
                    loss = margin_loss_fn(s_pos, s_neg, target)
                scaler.scale(loss).backward()
                scaler.unscale_(rank_opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(rank_opt)
                scaler.update()
                rstep += 1
                if rstep % 200 == 0 or rstep == 1:
                    acc = (s_pos > s_neg).float().mean().item()
                    print(f"[Stage2] step={rstep}/{args.rank_steps} rank_loss={loss.item():.4f} pair_acc={acc:.3f}")
            torch.save({"cfg": cfg.to_dict(), "state_dict": model.state_dict()}, args.output_dir / "best.pt")

    print(f"[Done] saved checkpoint to {args.output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
