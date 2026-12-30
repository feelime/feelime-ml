# 端侧拼音语境模型设计（关联 Issue #1）

面向 `feelime/feelime-ml#1` 与 `feelime/feelime#161` 的技术设计，目标是在 **≤ 50 MiB 模型资产、代表手机热推理 P50 ≤ 100 ms / P95 ≤ 200 ms** 的约束下，联合改进同音候选生成与整句排序，使完整全拼首选准确率达到双模型基线（`70.41%`）并进一步冲刺超过三模型基线（`74.81%`）。

---

## 1. 架构选型：单塔双向共享编码器 + 双轻量头（One-Tower Dual-Head）

| 维度 | 零微调双模型基线（116.4 MiB） | 三模型手机策略（229.5 MiB） | 单塔双头目标架构（本设计） |
| :--- | :--- | :--- | :--- |
| 组成 | `MacBERT-base` + `ELECTRA-small` | 双模型 + 中文 `GPT-2` | **单塔 6L/12L 轻量双向编码器（≤ 25–35 MiB INT8）** |
| 句内改错方式 | 长度 N 合批（N 份序列编码） | 同左 | **单次前向拼音感知 NAR 头（1 份序列编码）** |
| 候选判别方式 | `ElectraForPreTraining` 逐字 RTD（≤24 候选） | RTD + GPT-2 | **逐字 RTD 聚合分 + 词频分 + 拼写代价（低置信门控触发）** |
| 量化与词表策略 | 保留输入词表，输出投影裁至 7,322 汉字，`MatMul + Gather` 按通道 INT8 | 同左 | **沿用原输入词表 ID + 仅裁输出投影至 ~7,322 汉字 + `MatMul + Gather` INT8** |
| 参考耗时 | Linux 主机回放 70.41% | 一加 Ace 整条路径 P50 472 ms / P95 547 ms | **目标热推理 P50 ≤ 100 ms / P95 ≤ 200 ms（合批实测对拍）** |

### 核心设计要点

1. **M1 判别器底座升级为 `ELECTRA-small` 逐字 RTD（`eval_electra_zeroshot.py` + `model_context.py`）**：
   * 先保留**未经微调的 `hfl/chinese-electra-180g-small-discriminator`**（~14 MiB INT8）作为纯重排对照锚点；
   * M1 微调直接继承 `ElectraForPreTraining` 的逐字被替换检测（RTD）信号：仅对候选区间的 token 计算异常分聚合（`sum`、`mean`、`max`），再与 `libfeelime` 的 `freq_score`、`spell_cost` 做轻量融合，比整句 `[CLS]` 池化对单字同音错（如「回报进展」vs「汇报进展」）灵敏得多。
2. **保留原输入词表 ID + `Gather` INT8 + 仅裁输出投影**：
   * 不重排输入 `vocab.txt` token ID（与预训练 tokenizer、零微调基线 100% 兼容）；
   * 通过对 `MatMul` 与 `Gather`（Embedding 表）同时做动态/静态 INT8 量化，并仅将 M2 的 MLM 输出投影裁至 ~7,322 常用汉字，实现同等体积压缩而零 ID 映射摩擦。
3. **M2 路线 B：用 `MacBERT-base` 合批遮盖分布蒸馏单次前向 NAR 头**：
   * 以独立非 Nova 语料上 `hfl/chinese-macbert-base` 的合批逐字遮盖分布为教师，蒸馏到单塔编码器的**拼音感知单次前向 NAR 字预测头**（将 N 份序列编码降为 1 份，性能一律以合批实测耗时对拍），输出交回 `libfeelime` 受限束搜索。
4. **防退化与隐私护栏**：
   * 训练期对「把原本正确的首选改错」施加 `anti_regress_weight` 惩罚；随机 30% 丢弃左文、15% 打乱左文、50% 丢弃右文；
   * 端侧仅在低置信度时触发重排，保护用户自造词与高置信短词；密码与隐私场景禁用。

---

## 2. 统一三段漏斗评测口径

所有实验（零微调基线、M1 路线 A、M2 路线 B）均按 **空前文 / 打乱前文 / 真实前文** 分别报告以下核心指标，便于定位损失来源：

1. `pool_coverage`：正确答案进入候选池的比例（`(top1_ok + in_pool) / total`）；
2. `rerank_hit_given_pool`：进入候选池后排到首位的比例（`model_top1_hits / (top1_ok + in_pool)`）；
3. `model_top1` / `model_top5`：整体整句首选 / Top-5 准确率；
4. `fixed` / `broken` / `net_gain`：相对纯词库改对句数、**原本正确却被改错句数**及净增。

---

## 3. `libfeelime` 离线回放 JSONL 契约（`replay_schema.py`）

* `left_ctx` 截取末尾 ≤ 20 个 UTF-16 单元（不跨行），`right_ctx` 截取开头 ≤ 8 个 UTF-16 单元（不跨行）；
* 三分组：`top1_ok` / `in_pool` / `oop`（无答案组只用于路线 B 生成训练，严禁将错误候选强标为正例）；
* 严禁使用 Nova-eval 参与训练、蒸馏或调参；独立盲测集按文档 ID 切分后再切句并做跨集 5-gram 近重复过滤。

---

## 4. 分阶段里程碑（M0–M3）

| 里程碑 | 交付内容 | 关键验收指标 |
| :--- | :--- | :--- |
| **M0** | 固化回放契约、跨平台 `libfeelime` ctypes 回放器、三布局按键生成、独立盲测集 | 零跨集泄漏，三布局（全拼/自然码双拼/T9）可复现回放 |
| **M1（路线 A）** | 未微调 `ELECTRA-small` 零微调基线 + 微调 RTD 判别器（Top-2 / Top-12 / Top-24 对照） | 输出完整三段漏斗指标与空/乱/真前文消融，INT8 ≤ 18 MiB |
| **M2（路线 B）** | 单塔叠加拼音 Embedding + 单次前向 NAR 字预测头 + `MacBERT-base` 合批蒸馏 | 完整全拼 Top-1 ≥ `70.41%`，冲刺 > `74.81%` |
| **M3（部署验收）** | 固定长度桶（16/32/48/64）+ FP16/INT8 漂移核对 + 高通/联发科双 SoC 实测 | P50 ≤ 100 ms、P95 ≤ 200 ms、模型 ≤ 50 MiB |
