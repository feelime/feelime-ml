# Android 端侧集成指南

Feelime 主仓已内置 `com.microsoft.onnxruntime:onnxruntime-android:1.27.0`（用于手写识别），因此接入 P1 候选重排与 P2 语音句尾纠错**无需新增任何原生 `.so` 或第三方依赖**。

---

## 1. 合入代码到 Feelime 主仓

在 `feelime/feelime` 仓库根目录执行：

```bash
# 复制新增的端侧推理与单元测试文件
cp -r android-integration/app/* /path/to/feelime/app/

# 应用主仓挂载点补丁（RimeTextEngine / EngineFactory / FeelimeService / TranscriptPostProcessor）
git -C /path/to/feelime apply /path/to/feelime-ml/android-integration/feelime-main-integration.patch
```

在具备 JDK 17+ 的环境中运行单元测试验证：

```bash
cd /path/to/feelime
./gradlew :app:testDirectDebugUnitTest \
  --tests "com.feelime.ime.engine.CandidateRerankerTest" \
  --tests "com.feelime.ime.AsrCorrectorTest" \
  --tests "*Itn*"
```

---

## 2. 模型落地路径与静默降级

端侧加载器按以下优先级查找模型，**任一文件缺失或校验失败均自动静默降级为 no-op**：

| 模块 | 首选路径（运行时可热更/按需下载） | 兜底路径（开发调试打包） |
| :--- | :--- | :--- |
| **P1 候选重排** | `filesDir/models/reranker/{reranker.int8.onnx, vocab.txt}` | `assets/reranker/{reranker.int8.onnx, vocab.txt}` |
| **P2 语音纠错** | `filesDir/models/asr-corrector/{asr-corrector.int8.onnx, vocab.txt}` | `assets/asr-corrector/{asr-corrector.int8.onnx, vocab.txt}` |
| **P0 ITN 增强** | — | 原位替换 `assets/itn/itn-model.bin` |

### 本地调试直推（ADB）

```bash
# 以 debug 包（com.feelime.ime.dev）为例
adb shell mkdir -p /data/data/com.feelime.ime.dev/files/models/reranker
adb push reranker.int8.onnx /data/local/tmp/
adb push vocab.txt /data/local/tmp/
adb shell run-as com.feelime.ime.dev cp /data/local/tmp/reranker.int8.onnx files/models/reranker/
adb shell run-as com.feelime.ime.dev cp /data/local/tmp/vocab.txt files/models/reranker/
adb shell am force-stop com.feelime.ime.dev
```

---

## 3. 核心安全护栏

1. **Rime 候选绝对下标一致性**：`RimeTextEngine` 在重排前先登记全部 `shownCandidates[id] -> absoluteIndex`；仅重排第 0 页展示顺序；按下 `Space` 确认时若首位已被重排提升，直接通过 `rimeSelectCandidateAbsolute` 提交对应绝对下标，保证“所见即所上屏”。
2. **首位防抖**：`CandidateRerankerCore` 设有 `promoteMargin = 0.30f`，只有新首位综合得分显著高于原首位时才调换首位。
3. **语音纠错防幻觉**：`AsrCorrectorGuard` 仅允许等长汉字替换，要求新字置信度 `>= 0.85`、相对原字增益 `>= 0.35`、单句最多改 3 处，且绝不触碰数字、英文字母与标点。
