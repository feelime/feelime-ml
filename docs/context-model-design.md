# 端侧拼音语境模型设计（关联 Issue #1）

面向 `feelime/feelime-ml#1` 与 `feelime/feelime#161` 的技术设计，目标是在 **≤ 50 MiB 模型资产、代表手机热推理 P50 ≤ 100 ms / P95 ≤ 200 ms** 的约束下，联合改进同音候选生成与整句排序，使完整全拼首选准确率达到双模型基线（`70.41%`）并进一步冲刺超过三模型基线（`74.81%`）。

---

## 1. 架构选型：单塔双向共享编码器 + 双轻量头（One-Tower Dual-Head）

| 维度 | 原三模型实验版 | 单塔双头目标架构（本设计） |
| :--- | :--- | :--- |
| 模型资产体积 | ~229.5 MiB（MacBERT + ELECTRA + GPT-2） | **20–32 MiB（INT8，词表裁剪至 ~9,000）** |
| 句内改错方式 | 逐字遮盖循环跑 N 次 MacBERT | **单次前向拼音感知 NAR 头（1 次前向）** |
| 候选重排触发 | 全量最多 24 候选 | **低置信度门控触发，Top-8～12 候选复核** |
| 目标热推理延迟 | P50 472 ms / P95 547 ms（一加 Ace） | **P50 ≤ 100 ms / P95 ≤ 200 ms** |

### 核心组件

1. **词表裁剪共享底座（`prune_vocab.py`）**：
   * 从轻量中文双向预训练编码器（如 6L-384 ELECTRA/RoBERTa 或 MiniRBT）出发，按 `libfeelime` 默认词库将 21,128 词表裁剪至 `~8,500–10,000` token，保留预训练权重。
   * 仅此一步可减少约 6–10 MiB Embedding 体积，并让输出层计算提速约 2×。
2. **Head 1（路线 B，受限候选生成 / 逐位改错头）**：
   * 输入：`[CLS] + 左文(≤20 UTF-16) + [SEP] + 初始首选字(配音节 ID Embedding) + [SEP] + 右文(≤8 UTF-16) + [SEP]`。
   * 输出：每个拼音位置在合法同音字集合掩码（pinyin-constrained mask）下的字概率分布，交回 `libfeelime` 受限束搜索，解决 37% 正确答案不在原始候选池的问题。
3. **Head 2（路线 A / 路线 B 共享，整句判别排序头）**：
   * 融合编码器语义分与 `libfeelime` 词频分（`freq_score`）、拼写代价（`spell_cost`）。
   * 训练使用 ListNet 交叉熵 + 难负例 Margin Loss + **防退化惩罚（改错原首选正确样本加权）**。
   * 端侧采用两级门控：Head 1 高置信一致时跳过重排；保护用户自造词与高置信短词；继续输入/翻页/选词即作废旧任务；密码与隐私场景禁用。

---

## 2. `libfeelime` 离线回放 JSONL 契约（`replay_schema.py`）

每行一条样本，字段严格约定如下（严禁包含任何真实用户输入或个人隐私）：

```json
{
  "id": "doc0042-s003",
  "split": "train",
  "source": "zh-dialogue-open",
  "layout": "full_pinyin",
  "left_ctx": "请大家下午开会前先",
  "right_ctx": "，谢谢",
  "keys": "huibaojinzhan",
  "syllables": ["hui", "bao", "jin", "zhan"],
  "gold_text": "汇报进展",
  "bucket": "in_pool",
  "candidates": [
    {"text": "回报进展", "freq_score": -12.4, "spell_cost": 0.0, "cover_len": 13, "source": "dict"},
    {"text": "汇报进展", "freq_score": -13.1, "spell_cost": 0.0, "cover_len": 13, "source": "dict"}
  ]
}
```

* **边界截断**：`left_ctx` 按手机边界截取末尾 ≤ 20 个 UTF-16 单元（不跨行），`right_ctx` 截取开头 ≤ 8 个 UTF-16 单元（不跨行）。
* **三分组（`bucket`）**：
  * `top1_ok`：`candidates[0].text == gold_text`（必须保留，用于防误伤与反退化约束）
  * `in_pool`：`gold_text` 在 `candidates[1:]` 中（重排与难负例挖掘核心）
  * `oop`：`gold_text` 不在候选池中（仅用于路线 B 生成训练，**严禁将错误候选强标为正例**）

---

## 3. 数据治理与防泄漏纪律

1. **Nova-eval 严禁参与训练/蒸馏/调参**：仅在最终评测报数，日常选型与消融全部在独立 `dev` / `blind_test` 上完成。
2. **先分文档再切句**：`prepare_corpus.py` 按文档 ID 哈希划分 `train / dev / blind_test`，切句后再做跨集合字符 5-gram Jaccard 近重复过滤。
3. **上下文鲁棒增强**：训练期随机 30% 丢弃 `left_ctx`、15% 打乱 `left_ctx`、50% 丢弃 `right_ctx`。

---

## 4. 分阶段里程碑（M0–M3）

| 里程碑 | 目标与交付 | 关键验收指标 |
| :--- | :--- | :--- |
| **M0** | 固化回放契约、语料切分/去重、三布局按键生成、独立盲测集 | 零跨集泄漏，三布局（全拼/自然码双拼/T9）可复现回放 |
| **M1（路线 A）** | 词表裁剪 + 单塔双向判别器（Top-2 / Top-8 / Top-24 对照） | 摸清 ≤30 MiB / ≤80 ms 纯重排上限，产出完整消融表 |
| **M2（路线 B）** | 同底座叠加拼音 Embedding + 单次前向 NAR 字预测头 + 教师蒸馏 | 完整全拼 Top-1 ≥ `70.41%`，冲刺 > `74.81%` |
| **M3（部署验收）** | 固定长度桶（16/32/48/64）+ FP16/INT8 漂移核对 + 双 SoC 实测 | 高通 + 联发科实机 P50 ≤ 100 ms、P95 ≤ 200 ms、模型 ≤ 50 MiB |
