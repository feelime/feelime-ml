# -*- coding: utf-8 -*-
"""M1 / M2 端侧友好模型定义（CPU INT8 + WebGPU FP16 + QNN HTP NPU 全兼容）。

根据 Issue #1 端侧复测反馈升级（v0.4.1 / v0.5.1）：
1. M1 (`ElectraRtdReranker`)：
   - 保留 `hfl/chinese-electra-180g-small-discriminator` 原 21,128 词表 ID；
   - 融合层直接吃**未压扁的原始 RTD logit 统计量**（`-rtd_sum, -rtd_mean, -rtd_max`），
     彻底去掉 `sigmoid` 饱和导致的短词区分度塌缩；
   - 输入 `attention_mask` 为 `float32`，图内使用纯浮点 `(1.0 - mask)[:, None, None, :] * -10000.0`
     直接送入 `electra.encoder`，零 `Equal / Where` 节点；
   - 初始化即修补 `LayerNorm.eps >= 1e-5` 且 `GELU(approximate="tanh")`，零 `Erf` 节点。
2. M2 (`MiniRbtMaskedScorer`)：
   - 基于预训练中文小 MLM 底座（如 `hfl/minirbt-h256`）裁剪 MLM 输出投影至 7,322 简体汉字，
     零从头初始化大分类头，彻底不与 M1 RTD 互伤；
   - 仅看 `init_text + 上下文`（不依赖端侧不可用的标准答案 `syllable_ids`），为 `libfeelime fe_masked`
     提供 15 MiB 级逐字打分，替代 104 MiB MacBERT。
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
from transformers import AutoModelForMaskedLM, ElectraForPreTraining

from export_3backend import patch_model_for_edge


class ElectraRtdReranker(nn.Module):
    """M1 v0.4.1：原始 RTD logit + 稳定词频差 + 纯浮点掩码（三端导出友好）。"""

    def __init__(self, base_model: str = "hfl/chinese-electra-180g-small-discriminator"):
        super().__init__()
        pretrained = ElectraForPreTraining.from_pretrained(base_model)
        self.electra = pretrained.electra
        self.rtd_dense = pretrained.discriminator_predictions.dense
        self.rtd_act = nn.GELU(approximate="tanh")
        self.rtd_proj = pretrained.discriminator_predictions.dense_prediction
        patch_model_for_edge(self)

        # 5 维融合特征：[-rtd_sum, -rtd_mean, -rtd_max, clipped_freq_diff, spell_cost]
        self.fuse = nn.Linear(5, 1)
        with torch.no_grad():
            self.fuse.weight.copy_(torch.tensor([[0.15, 0.35, 0.50, 0.30, -0.50]]))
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
            attention_mask: [B, T] float32（1.0 为有效 token，0.0 为 PAD）
            cand_mask:      [B, T] float32（仅候选字位置为 1.0，其余 0.0）
            prior_feats:    [B, 2] float32 -> (clipped_freq_diff, spell_cost)
        Returns:
            scores:         [B] float32
        """
        emb = self.electra.embeddings(input_ids=input_ids)
        if hasattr(self.electra, "embeddings_project"):
            emb = self.electra.embeddings_project(emb)

        # 纯浮点 attention bias，避免 HF 内部生成 Equal / Where / finfo.min(-3.4e38)
        ext_mask = (1.0 - attention_mask).unsqueeze(1).unsqueeze(2) * -10000.0
        hidden = self.electra.encoder(emb, attention_mask=ext_mask).last_hidden_state
        rtd_logits = self.rtd_proj(self.rtd_act(self.rtd_dense(hidden))).squeeze(-1)  # [B, T]

        cand_len = cand_mask.sum(dim=-1).clamp_min(1.0)
        rtd_sum = (rtd_logits * cand_mask).sum(dim=-1)
        rtd_mean = rtd_sum / cand_len
        # 非候选位用 -100.0 掩蔽后取 max（纯浮点，零 Where 算子）
        rtd_max = (rtd_logits * cand_mask + (1.0 - cand_mask) * -100.0).max(dim=-1).values

        feats = torch.stack([-rtd_sum, -rtd_mean, -rtd_max], dim=-1)  # [B, 3]
        full = torch.cat([feats, prior_feats], dim=-1)  # [B, 5]
        return self.fuse(full).squeeze(-1)


class MiniRbtMaskedScorer(nn.Module):
    """M2 v0.5.1：基于预训练小 MLM（MiniRBT-h256）裁剪至 7,322 简体汉字的逐字打分器。

    - 输入仅需 `[CLS] left + init_text + right [SEP]`（无需标准答案 syllable_ids）
    - 保留原输入词表 ID（21,128），仅将输出线性层裁剪为 7,322 简体汉字
    - 纯浮点 attention_mask + LayerNorm.eps>=1e-5 + GELU(tanh)，三端导出零 Erf/Where
    """

    def __init__(self, base_model: str, han_token_ids: Sequence[int]):
        super().__init__()
        mlm = AutoModelForMaskedLM.from_pretrained(base_model)
        self.bert = mlm.bert
        self.transform = mlm.cls.predictions.transform

        # 从预训练 MLM decoder 直接切片出 7,322 简体汉字权重与偏置（开局即高准确率）
        old_dec = mlm.cls.predictions.decoder
        idx = torch.tensor(list(han_token_ids), dtype=torch.long)
        hidden = old_dec.in_features
        self.han_head = nn.Linear(hidden, len(han_token_ids))
        with torch.no_grad():
            self.han_head.weight.copy_(old_dec.weight.index_select(0, idx))
            if old_dec.bias is not None:
                self.han_head.bias.copy_(old_dec.bias.index_select(0, idx))
            elif hasattr(mlm.cls.predictions, "bias") and mlm.cls.predictions.bias is not None:
                self.han_head.bias.copy_(mlm.cls.predictions.bias.index_select(0, idx))
            else:
                self.han_head.bias.zero_()

        patch_model_for_edge(self)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids:      [B, T] int64
            attention_mask: [B, T] float32
        Returns:
            han_logits:     [B, T, num_han] float32
        """
        emb = self.bert.embeddings(input_ids=input_ids)
        ext_mask = (1.0 - attention_mask).unsqueeze(1).unsqueeze(2) * -10000.0
        hidden = self.bert.encoder(emb, attention_mask=ext_mask).last_hidden_state
        return self.han_head(self.transform(hidden))
