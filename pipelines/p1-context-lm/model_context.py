# -*- coding: utf-8 -*-
"""M1 / M2 单塔双向共享编码器 + 双轻量头（One-Tower Dual-Head）。

根据 Issue #1 实测反馈升级：
1. Route A (`ElectraRtdReranker`)：
   直接继承 `hfl/chinese-electra-180g-small-discriminator`（`ElectraForPreTraining`）的
   逐字被替换检测（RTD）信号，对候选区间内每个字的异常概率做 `sum / mean / max` 聚合，
   并与 `libfeelime` 的词频分、拼写代价轻量融合——保留原输入词表 ID，配合 `MatMul + Gather`
   动态 INT8 量化后仅 ~14 MiB。
2. Route B (`PinyinAwareContextModel`)：
   在共享双向编码器上叠加 `syllable_emb` 与单次前向非自回归（NAR）字预测头，
   输出投影仅裁剪到常用汉字子集（默认 ~7,322 汉字，保留原输入词表 ID），供 `libfeelime`
   在合法同音字掩码内做受限束搜索，同时共用逐字 RTD 判别头复核。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, ElectraForPreTraining


class ElectraRtdReranker(nn.Module):
    """M1 路线 A：基于 ELECTRA 逐字 RTD 信号的轻量候选判别器。"""

    def __init__(self, base_model: str = "hfl/chinese-electra-180g-small-discriminator"):
        super().__init__()
        self.electra = ElectraForPreTraining.from_pretrained(base_model)
        # 5 维融合特征：[-rtd_sum, -rtd_mean, -rtd_max, norm_freq_score, spell_cost]
        self.fuse = nn.Linear(5, 1)
        with torch.no_grad():
            self.fuse.weight.copy_(torch.tensor([[0.6, 0.2, 0.6, 0.25, -0.5]]))
            self.fuse.bias.zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cand_mask: torch.Tensor,
        prior_feats: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids:      [B, T] int64（原输入词表 ID，不重排）
            attention_mask: [B, T] int64
            cand_mask:      [B, T] float32（仅候选字位置为 1.0，其余 0.0）
            prior_feats:    [B, 2] float32 -> (norm_freq_score, spell_cost)
        Returns:
            scores:         [B] float32
        """
        rtd_logits = self.electra(input_ids=input_ids, attention_mask=attention_mask).logits  # [B, T]
        rtd_probs = torch.sigmoid(rtd_logits)
        masked = rtd_probs * cand_mask
        cand_len = cand_mask.sum(dim=-1).clamp_min(1.0)
        rtd_sum = masked.sum(dim=-1)
        rtd_mean = rtd_sum / cand_len
        rtd_max = masked.max(dim=-1).values

        feats = torch.stack([-rtd_sum, -rtd_mean, -rtd_max], dim=-1)  # [B, 3]
        full = torch.cat([feats, prior_feats], dim=-1)  # [B, 5]
        return self.fuse(full).squeeze(-1)


class PinyinAwareContextModel(nn.Module):
    """M2 路线 B：保留原输入词表 ID + 仅裁输出投影至常用汉字子集的单塔双头模型。"""

    def __init__(
        self,
        encoder_name: str,
        output_han_size: int = 7322,
        num_syllables: int = 440,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden = self.encoder.config.hidden_size
        self.syllable_emb = nn.Embedding(num_syllables, hidden, padding_idx=0)
        self.dropout = nn.Dropout(dropout)

        # Head 1: 单次前向 NAR 受限汉字预测头（仅投影到 ~7,322 汉字，不膨胀体积）
        self.char_proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.char_head = nn.Linear(hidden, output_han_size)

        # Head 2: 逐字 RTD 异常检测头（供整句复核与低置信门控）
        self.rtd_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        syllable_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            han_logits: [B, T, output_han_size] 供 libfeelime 在合法同音字掩码下束搜索
            rtd_logits: [B, T] 逐字异常分（越大越疑似错字）
        """
        tok_emb = self.encoder.embeddings.word_embeddings(input_ids)
        syl_emb = self.syllable_emb(syllable_ids)
        out = self.encoder(inputs_embeds=tok_emb + syl_emb, attention_mask=attention_mask)
        h = self.dropout(out.last_hidden_state)
        han_logits = self.char_head(self.char_proj(h))
        rtd_logits = self.rtd_head(h).squeeze(-1)
        return han_logits, rtd_logits
