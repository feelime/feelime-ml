# -*- coding: utf-8 -*-
"""M1 / M2 单塔双向共享编码器 + 双轻量头（One-Tower Dual-Head）。

支持两种实验路线共享同一套裁剪词表双向底座：
1. Route A (`ContextReranker`)：
   输入 `[CLS] + left_ctx + [SEP] + candidate + [SEP] + right_ctx + [SEP]`，
   融合 `libfeelime` 的词频分与拼写代价输出整句标量分。
2. Route B (`PinyinAwareContextModel`)：
   在同底座上叠加 `syllable_emb`（音节 ID Embedding）与单次前向非自回归（NAR）
   字预测头 `char_head`（供 `libfeelime` 在合法同音字掩码内受限束搜索），并共用
   `rerank_head` 做整句复核。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class ContextReranker(nn.Module):
    """M1 路线 A：轻量单塔候选判别器，融合语义分与引擎先验特征。"""

    def __init__(self, encoder_dir: str, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_dir)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.sem_head = nn.Linear(hidden, 1)
        # 可学习先验融合权重：[sem_score, norm_freq_score, spell_cost]
        self.fuse = nn.Linear(3, 1)
        with torch.no_grad():
            self.fuse.weight.copy_(torch.tensor([[1.0, 0.3, -0.5]]))
            self.fuse.bias.zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prior_feats: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids:      [B, T] int64
            attention_mask: [B, T] int64
            prior_feats:    [B, 2] float32 -> (norm_freq_score, spell_cost)
        Returns:
            scores:         [B] float32
        """
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_vec = self.dropout(out.last_hidden_state[:, 0, :])
        sem = self.sem_head(cls_vec)  # [B, 1]
        feats = torch.cat([sem, prior_feats], dim=-1)  # [B, 3]
        return self.fuse(feats).squeeze(-1)


class PinyinAwareContextModel(nn.Module):
    """M2 路线 B：拼音感知单塔双头（单次前向 NAR 受限字预测 + 整句判别排序）。"""

    def __init__(self, encoder_dir: str, num_syllables: int = 440, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_dir)
        hidden = self.encoder.config.hidden_size
        vocab_size = self.encoder.config.vocab_size
        self.syllable_emb = nn.Embedding(num_syllables, hidden, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        # Head 1: 单次前向 NAR 字预测头（权重共享 word_embeddings 省体积）
        self.char_proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.char_head = nn.Linear(hidden, vocab_size, bias=True)
        self.char_head.weight = self.encoder.embeddings.word_embeddings.weight

        # Head 2: 整句判别重排头
        self.rerank_head = nn.Linear(hidden, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        syllable_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            char_logits:  [B, T, vocab_size] 供 libfeelime 在合法同音字掩码下束搜索
            sent_scores:  [B] 整句语义打分
        """
        tok_emb = self.encoder.embeddings.word_embeddings(input_ids)
        syl_emb = self.syllable_emb(syllable_ids)
        # 注入拼音感知特征后再走位置编码与双向 Transformer
        inputs_embeds = tok_emb + syl_emb
        out = self.encoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        h = self.dropout(out.last_hidden_state)
        char_logits = self.char_head(self.char_proj(h))
        sent_scores = self.rerank_head(h[:, 0, :]).squeeze(-1)
        return char_logits, sent_scores
