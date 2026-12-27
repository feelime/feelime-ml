# 使用 Google Colab 训练 Feelime 端侧模型指南

本指南说明如何**零额外付费**（利用 Colab 免费 T4 或 Google One / Google AI Pro / Ultra 订阅自带的 Colab 计算单元，如 L4 / A100）完成 P0 / P1 / P2 三套模型的训练、量化导出与产物下载。

---

## 1. GPU 与额度选择建议（避免额外扣费）

* **绝对不要点击任何 “Pay As You Go / Purchase compute units” 升级弹窗**。
* **推荐显卡选择**：
  * **L4（推荐，Google AI Pro / Ultra 自带额度）**：24 GB 显存、支持 `bfloat16`，P1 全流程仅需 ~3 分钟，P0+P2 约 6–8 分钟，消耗计算单元极少。
  * **T4（免费版可用）**：16 GB 显存、自动切换 `fp16` 混合精度，P1 全流程约 8–12 分钟。
* **省额度铁律**：训练完成并下载完 `.zip` 产物后，立即点击菜单 **Runtime → Disconnect and delete runtime**，防止空闲会话继续消耗计算单元。

---

## 2. 一键运行 P1（拼音 / 双拼候选重排模型）

1. 打开 [https://colab.research.google.com/](https://colab.research.google.com/)。
2. 点击 **Upload notebook**，上传本仓库的 `pipelines/p1-reranker/feelime_reranker_colab.ipynb`。
3. 核对右上角运行时类型为 **L4** 或 **T4**（菜单 **Runtime → Change runtime type → Hardware accelerator: GPU**）。
4. 点击工具栏 **▶ Run all**，Notebook 将自动依次执行：
   * 安装 `torch / datasets / onnx / onnxscript / onnxruntime`
   * 从公开仓库 `feelime/feelime` 稀疏拉取默认词库 `scripts/data/luna_pinyin.table.txt`（或使用内嵌词表）
   * 生成 8,192 字符对齐词表 `vocab.txt`
   * 从 HuggingFace 流式拉取 `wikimedia/wikipedia` (`20231101.zh`) 200,000 条中文短句
   * Stage 1（通用中文 LM 预训练）+ Stage 2（48,000 组 Rime 同音混淆对排序微调）
   * 导出 `reranker.int8.onnx`（~10.7 MB）、跑 CPU 2 线程延迟基准并生成 `reranker-metainfo.json`
   * 自动弹出浏览器下载 `feelime-reranker-dist.zip`

---

## 3. 运行 P0（ITN 教师蒸馏）与 P2（语音句尾同音字纠错）

### P0：ITN 开放面软标签蒸馏
在 Colab 终端或代码单元中运行（需准备 Feelime 主仓的 `scripts/itn-train/` 目录）：

```bash
pip install -q torch transformers accelerate datasets
python3 pipelines/p0-itn/distill_itn_colab.py \
  --itn-dir /path/to/feelime/scripts/itn-train \
  --out-model /content/itn-model.bin \
  --teacher Qwen/Qwen2.5-3B-Instruct \
  --mine-samples 2500 \
  --fp-weight 2.2
```

### P2：语音句尾同音字纠错（MiniRBT INT8 ONNX）
```bash
pip install -q torch transformers datasets onnx onnxscript onnxruntime
python3 pipelines/p2-asr-corrector/build_confusion_data.py \
  --table /path/to/feelime/scripts/data/luna_pinyin.table.txt \
  --out-dir /content/p2/data \
  --num-samples 60000

python3 pipelines/p2-asr-corrector/train_and_export.py \
  --data-dir /content/p2/data \
  --base-model hfl/minirbt-h256 \
  --out-dir /content/p2/dist \
  --epochs 2 \
  --batch-size 64
```

---

## 4. 实战避坑手册（踩坑总结）

1. **`Too many sessions` 弹窗**：
   * Colab 限制同一账号同时活跃的 GPU 会话数。点击 **Manage sessions**，终止不再使用的旧 Notebook 会话后再点 **Run all**。
2. **PyTorch 2.9+ / Python 3.13 导出 ONNX 报 `ModuleNotFoundError`（缺 `onnxscript`）**：
   * Colab 最新镜像默认启用 dynamo ONNX 导出器，安装依赖时**务必带上 `onnxscript`**（`pip install -q onnx onnxscript onnxruntime`）。
3. **HuggingFace `datasets` 流式拉取脚本在打印完成后挂起不退出**：
   * 流式读取的后台连接线程有时在 Python 退出时阻塞。建议把语料拉取放在独立子脚本中，落盘 `flush()` 后调用 `os._exit(0)` 立即退出。
4. **国内/代理环境与 HuggingFace 语料选择**：
   * Colab 虚拟机位于 Google 海外机房，直连 HuggingFace 速度极快（百兆级）；优先选用官方公开 Parquet 数据集（如 `wikimedia/wikipedia` `20231101.zh`），避免依赖已弃用或需鉴权的社区脚本数据集。
5. **查看实时训练日志**：
   * 在 Colab Cell 中执行 Python 脚本时加上 `PYTHONUNBUFFERED=1`，可实时看到每个 step 的 loss 与验证集指标，避免缓冲导致看起来像卡住。
