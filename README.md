# Feelime ML

简体中文 | [English](README.en.md)

面向离线优先 Android 输入法 [Feelime](https://github.com/feelime/feelime) 的端侧轻量化模型训练管线与 Android ONNX 集成方案。

所有模型均围绕 Feelime 默认词库（`rime-frost` / `luna_pinyin.table.txt`）与现有 `onnxruntime-android:1.27.0` 依赖设计，**可完全利用 Google Colab 免费或 Google One 订阅自带 GPU 额度（如 T4 / L4 / A100）完成训练，无需额外付费**。

---

## 模块总览

| 阶段 | 目录 | 任务目标 | 模型方案与端侧预算 | 端侧接入位置 |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | `pipelines/p0-itn/` | 语音识别数字规范化（ITN 开放面精度提升） | Colab GPU 教师模型软标签蒸馏 → 原位导出 `itn-model.bin`（~30–100 KB，<0.1 ms） | `ItnClassifier.kt`（零运行时改动） |
| **P1** | `pipelines/p1-reranker/` | 全拼 / 双拼 / T9 轻量上下文重排（因果基线） | Tiny Char-GPT（4.7M 参数，词表对齐默认词库）→ **INT8 ONNX 10.76 MB，CPU 平均 10.01 ms** | `CandidateReranker.kt` + `RimeTextEngine.kt` |
| **P1-v2** | `pipelines/p1-context-lm/` | 联合同音候选生成与整句排序（[Issue #1](https://github.com/feelime/feelime-ml/issues/1)） | 词表裁剪单塔双头双向编码器（≤32 MiB INT8，详见 [docs/context-model-design.md](docs/context-model-design.md)） | `libfeelime` 离线回放 + 受限搜索 |
| **P2** | `pipelines/p2-asr-corrector/` | 语音句尾同音字纠错 | 轻量中文 MLM（`hfl/minirbt-h256`）→ **INT8 ONNX ≤ 13 MB，<35 ms** | `AsrCorrector.kt` + `TranscriptPostProcessor.kt` |

---

## P1 实测指标（v0.1.0，NVIDIA L4 训练）

* **词表对齐**：从 Feelime 默认词库（654,185 词条）提取 8,192 token 字符词表（覆盖 8,086 个高频汉字）。
* **两阶段训练**：
  * Stage 1（`wikimedia/wikipedia` `20231101.zh` 200,000 条中文短句，`bfloat16`）：3 epoch 验证集 `val_loss = 3.7824`（PPL `43.92`），L4 用时约 96 秒。
  * Stage 2（48,000 组基于默认词库 10,273 个同音编码构建的同音混淆对排序微调）：**同音词对排序准确率 `98.4%`**。
* **端侧体积与延迟**：
  * `reranker.int8.onnx`：**`10.76 MB`**（`11,281,879` 字节，压缩后 `9.6 MB`）
  * CPU 2 线程（Batch=8 候选，SeqLen=28）：平均 **`10.01 ms`**

---

## 仓库结构

```text
feelime-ml/
├── README.md                        # 项目总览与指标
├── AGENTS.md                        # 面向 AI Agent 的工程约定、红线与脱敏验收
├── docs/
│   ├── colab-guide.md               # Google Colab 零额外付费完整操作指南与避坑手册
│   └── android-integration.md       # Android 端侧接入、安全护栏与分发契约
├── pipelines/
│   ├── p0-itn/                      # P0 语音数字 ITN 教师蒸馏脚本
│   ├── p1-reranker/                 # P1 拼音/双拼候选重排训练、导出与 Colab Notebook
│   └── p2-asr-corrector/            # P2 语音句尾同音字纠错混淆数据构建与微调导出
├── android-integration/             # 可直接合入 feelime/feelime 的 Kotlin 代码、单测与 patch
├── artifacts/                       # 轻量化元数据（metainfo.json / vocab.txt / 评估报告）
└── scripts/
    └── check-sanitize.sh            # 提交前脱敏扫描脚本（拦截本机路径、用户名、密钥）
```

---

## 快速开始

### 1. 使用 Google Colab 复现训练

详见 [docs/colab-guide.md](docs/colab-guide.md)。最简方式：
1. 打开 [Google Colab](https://colab.research.google.com/)，选择 `Upload notebook`，上传 `pipelines/p1-reranker/feelime_reranker_colab.ipynb`。
2. 确认运行时为 T4 / L4（免费或订阅自带额度，不额外付费），点击 **Run all**。
3. 运行结束后浏览器自动下载 `feelime-reranker-dist.zip`（含 `reranker.int8.onnx`、`vocab.txt`、`reranker-metainfo.json`）。

### 2. 在 Feelime Android 端侧启用模型

详见 [docs/android-integration.md](docs/android-integration.md)：
* 将 `android-integration/feelime-main-integration.patch` 与新增 Kotlin 文件合入 `feelime/feelime`。
* 将训练产出的 `reranker.int8.onnx` 与 `vocab.txt` 放入设备的 `files/models/reranker/`（或通过 `feelime/distribution` 下发）。
* 模型缺失或关闭时端侧模块自动静默降级为 no-op，不影响原有输入法功能。

---

## 许可证

遵循 [Apache License 2.0](LICENSE)。
