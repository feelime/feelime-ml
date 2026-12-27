# AGENTS.md — AI Agent 协作指南

本文件为参与 `feelime/feelime-ml` 开发的 AI Agent 提供架构契约、工程红线、脱敏守卫与验收命令。

---

## 1. 项目定位与边界

* 本仓库负责 **Feelime 端侧小模型的离线训练管线（Colab GPU）、量化导出、评估报告与 Android 侧参考集成代码**。
* 主客户端代码在 `feelime/feelime`，大体积模型二进制分发在 `feelime/distribution` 或本仓库的 GitHub Releases。
* **严禁将 >5 MB 的 `.onnx` / `.pt` / `.zip` 权重文件直接提交进 Git 历史**；只提交脚本、配置、词表、`*-metainfo.json` 与评估报告，二进制模型统一挂到 GitHub Release。

---

## 2. 端侧与训练侧的强契约（不可破坏）

### P0：ITN 开放面分类器（`pipelines/p0-itn/`）
* 二进制导出格式必须与主仓 `ItnClassifier.kt` 逐字节对齐：大端序 `>IIIf`（`magic=0x49544E31`, `slots=1<<18`, `count`, `bias`）+ `count × >If`。
* 开放面边界定义必须复用 `scripts/itn-train/verdict.py` 与 `train.py` 的特征与 FNV-1a 哈希实现，禁止在训练脚本里另起炉灶改写哈希逻辑。

### P1：拼音 / 双拼上下文重排（`pipelines/p1-reranker/`）
* **词表对齐**：`extract_vocab.py` 产出的 `vocab.txt` 固定前 4 个特殊 token 为 `<pad>=0`, `<unk>=1`, `<bos>=2`, `<eos>=3`，与 `CandidateReranker.kt` 中 `RerankerVocab` 常量严格一致。
* **ONNX I/O 契约**：输入 `input_ids: int64 [batch, seq]`，输出 `logits: float32 [batch, seq, vocab_size]`；必须显式使用基础 `matmul + softmax`（避免导出端侧不支持的融合算子），且在 PyTorch 2.9+ 环境中确保安装 `onnxscript` 或使用兼容导出参数。
* **体积与延迟预算**：INT8 动态量化后 `reranker.int8.onnx <= 15 MB`，CPU 2 线程（`B=8, T=28`）平均延迟 `<= 15 ms`。
* **Rime 绝对下标安全**：`CandidateReranker.rerank()` 只能返回输入 `List<Candidate>` 的严格置换，不得篡改 `Candidate.id`；`RimeTextEngine` 在 `Space` 确认时必须按重排后首位对应的绝对下标精确提交。

### P2：语音句尾同音字纠错（`pipelines/p2-asr-corrector/`）
* **等长约束**：训练数据与端侧 `AsrCorrectorGuard` 均强制等长单字替换，禁止增删字，绝不修改数字、ASCII 与标点。
* **ONNX I/O 契约**：输入 `input_ids: int64 [1, seq]`, `attention_mask: int64 [1, seq]`，输出 `logits: float32 [1, seq, vocab_size]`。
* **防误改护栏**：端侧必须保留置信度（`minConfidence >= 0.85`）、概率增益（`minGain >= 0.35`）与单句最大修改上限（`maxEdits <= 3`）。

---

## 3. 脱敏与隐私红线（每次提交前必跑）

本仓库为公开仓库，**绝对禁止提交以下内容**：
* 任何本机用户主目录绝对路径、系统临时目录路径或本机磁盘挂载路径
* 任何个人用户名、内网主机名、内网域名、个人邮箱、API Token、SSH 私钥或云盘 Cookie
* 任何未脱敏的用户真实聊天记录或个人语音录音

每次 `git commit` / `git push` 前，**必须**执行仓库内置脱敏检查脚本并保证返回码为 `0`：

```bash
bash scripts/check-sanitize.sh
```

---

## 4. 常用验证命令

```bash
# 1. 全仓脱敏扫描
bash scripts/check-sanitize.sh

# 2. 全部 Python 训练/导出脚本语法校验
python3 -m py_compile \
  pipelines/p0-itn/distill_itn_colab.py \
  pipelines/p1-reranker/extract_vocab.py \
  pipelines/p1-reranker/model.py \
  pipelines/p1-reranker/train_reranker.py \
  pipelines/p1-reranker/export_onnx.py \
  pipelines/p2-asr-corrector/build_confusion_data.py \
  pipelines/p2-asr-corrector/train_and_export.py

# 3. 校验 Colab Notebook JSON 结构
python3 -c "import json; json.load(open('pipelines/p1-reranker/feelime_reranker_colab.ipynb'))"

# 4. 在 feelime Android 主仓（需 JDK 17+）运行新增单测
./gradlew :app:testDirectDebugUnitTest \
  --tests "com.feelime.ime.engine.CandidateRerankerTest" \
  --tests "com.feelime.ime.AsrCorrectorTest" \
  --tests "*Itn*"
```
