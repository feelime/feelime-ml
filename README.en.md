# Feelime ML

[简体中文](README.md) | English

On-device lightweight model training pipelines (Google Colab GPU) and Android ONNX integration for the offline-first Android IME [Feelime](https://github.com/feelime/feelime).

All models are aligned with Feelime's default lexicon (`rime-frost` / `luna_pinyin.table.txt`) and reuse Feelime's existing `onnxruntime-android:1.27.0` runtime with **zero new native dependencies**. Every pipeline can be trained using Google Colab's free tier or included Google One / Google AI Pro / Ultra GPU quota (T4 / L4 / A100) at **zero extra cost**.

---

## Pipelines Overview

| Stage | Directory | Goal | Model & On-Device Budget | Android Hook |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | `pipelines/p0-itn/` | Spoken-number ITN (open-surface precision boost) | Colab GPU teacher soft-label distillation → in-place `itn-model.bin` (~30–100 KB, <0.1 ms) | `ItnClassifier.kt` (zero runtime changes) |
| **P1** | `pipelines/p1-reranker/` | Full Pinyin / Shuangpin / T9 lightweight context reranker (causal baseline) | Tiny Char-GPT (4.7M params, lexicon-aligned 8,192 vocab) → **INT8 ONNX 10.76 MB, 10.01 ms CPU avg** | `CandidateReranker.kt` + `RimeTextEngine.kt` |
| **P1-v2** | `pipelines/p1-context-lm/` | Joint homophone candidate generation & full-sentence reranking ([Issue #1](https://github.com/feelime/feelime-ml/issues/1)) | Vocab-pruned One-Tower Dual-Head bidirectional encoder (≤32 MiB INT8, see [docs/context-model-design.md](docs/context-model-design.md)) | `libfeelime` offline replay + constrained search |
| **P2** | `pipelines/p2-asr-corrector/` | Final-pass ASR homophone correction | Lightweight Chinese MLM (`hfl/minirbt-h256`) → **INT8 ONNX ≤ 13 MB, <35 ms** | `AsrCorrector.kt` + `TranscriptPostProcessor.kt` |

---

## P1 Benchmark Results (`v0.1.0`, trained on NVIDIA L4)

* **Lexicon Alignment**: 8,192-token character vocabulary extracted from Feelime's default lexicon (654,185 entries, covering 8,086 high-frequency CJK characters).
* **Two-Stage Training**:
  * **Stage 1 (Causal LM pretraining)**: 200,000 Chinese sentences from `wikimedia/wikipedia` (`20231101.zh`), `bfloat16`, 3 epochs (~96s on L4) → validation `val_loss = 3.7824` (PPL `43.92`).
  * **Stage 2 (Rime homophone ranking fine-tuning)**: 48,000 hard-negative homophone pairs built from 10,273 homophone codes in `luna_pinyin.table.txt` → **98.4% pairwise ranking accuracy**.
* **On-Device Footprint & Latency**:
  * `reranker.int8.onnx`: **10.76 MB** (`11,281,879` bytes; `9.6 MB` zipped in [v0.1.0 Release](https://github.com/feelime/feelime-ml/releases/tag/v0.1.0))
  * CPU 2 threads (Batch = 8 candidates, SeqLen = 28): **10.01 ms avg**

---

## Repository Layout

```text
feelime-ml/
├── README.md                        # Default README (Simplified Chinese)
├── README.en.md                     # English README
├── AGENTS.md                        # Engineering contracts, guardrails & sanitization guide for AI agents
├── docs/
│   ├── colab-guide.md               # Zero-extra-cost Google Colab guide & troubleshooting
│   └── android-integration.md       # Android integration, guardrails & distribution spec
├── pipelines/
│   ├── p0-itn/                      # P0 ITN teacher distillation script
│   ├── p1-reranker/                 # P1 Pinyin/Shuangpin reranker training, ONNX export & Colab notebook
│   └── p2-asr-corrector/            # P2 ASR homophone confusion data builder & MiniRBT exporter
├── android-integration/             # Drop-in Kotlin classes, JVM unit tests & git patch for feelime/feelime
├── artifacts/                       # Lightweight metadata (metainfo.json / vocab.txt / eval reports)
└── scripts/
    └── check-sanitize.sh            # Pre-commit sanitization guard (blocks local paths, emails & secrets)
```

---

## Quick Start

### 1. Train on Google Colab (Zero Extra Cost)

See [docs/colab-guide.md](docs/colab-guide.md) for the full walkthrough. Quick steps:
1. Open [Google Colab](https://colab.research.google.com/) and upload `pipelines/p1-reranker/feelime_reranker_colab.ipynb`.
2. Ensure GPU runtime is set to **L4** or **T4** (free or included subscription quota — do not purchase extra compute units).
3. Click **▶ Run all**. When finished, your browser automatically downloads `feelime-reranker-dist.zip` (`reranker.int8.onnx`, `vocab.txt`, `reranker-metainfo.json`).

### 2. Integrate into Feelime Android

See [docs/android-integration.md](docs/android-integration.md):
* Copy `android-integration/app/*` and apply `android-integration/feelime-main-integration.patch` to `feelime/feelime`.
* Push `reranker.int8.onnx` and `vocab.txt` to the device's `files/models/reranker/` (or distribute via `feelime/distribution`).
* When model files are absent or disabled, all ML hooks silently degrade to zero-overhead no-ops.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
