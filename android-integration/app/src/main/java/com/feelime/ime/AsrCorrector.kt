package com.feelime.ime

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.io.File
import java.nio.LongBuffer
import kotlin.math.exp

/**
 * 语音句尾同音字纠错安全护栏（纯 Kotlin，JVM 单测覆盖）。
 *
 * 原则：宁少改不误改。
 * - 只允许对单个汉字位置做等长替换，绝不修改数字、英文字母与标点。
 * - 只有当新字概率 >= [minConfidence] 且相对原字的概率优势 >= [minGain] 时才替换。
 * - 单句最多改 [maxEdits] 处，超限时保留置信度最高的若干处，防止异常输入引发整句崩坏。
 */
object AsrCorrectorGuard {
    data class ProposedEdit(
        val index: Int,
        val replacement: Char,
        val confidence: Float,
        val gain: Float,
    )

    fun isCjk(ch: Char): Boolean {
        val cp = ch.code
        return cp in 0x4E00..0x9FFF || cp in 0x3400..0x4DBF
    }

    fun applyEdits(
        original: String,
        proposals: List<ProposedEdit>,
        minConfidence: Float = 0.85f,
        minGain: Float = 0.35f,
        maxEdits: Int = 3,
    ): String {
        if (original.isEmpty() || proposals.isEmpty()) return original
        val accepted = proposals
            .filter { p ->
                p.index in original.indices &&
                    isCjk(original[p.index]) &&
                    isCjk(p.replacement) &&
                    p.replacement != original[p.index] &&
                    p.confidence >= minConfidence &&
                    p.gain >= minGain
            }
            .sortedByDescending { it.gain }
            .take(maxEdits)
        if (accepted.isEmpty()) return original
        val chars = original.toCharArray()
        for (edit in accepted) {
            chars[edit.index] = edit.replacement
        }
        return String(chars)
    }
}

/**
 * 端侧轻量 ONNX 语音句尾纠错器（对应 `scripts/ml-train/asr-corrector/`）。
 *
 * 模型文件未落地时保持静默 no-op（[isAvailable] == false），不影响现有语音链路。
 */
class OnnxAsrCorrector(context: Context) {
    private val appContext = context.applicationContext
    @Volatile private var session: OrtSession? = null
    @Volatile private var initialized = false
    private var env: OrtEnvironment? = null
    private var idToToken: List<String> = emptyList()
    private var tokenToId: HashMap<String, Int> = HashMap()
    private var clsId = 101
    private var sepId = 102
    private var unkId = 100

    val isAvailable: Boolean
        get() {
            if (!initialized) ensureInit()
            return session != null
        }

    fun correct(text: String): String {
        if (text.length < 4 || text.length > MAX_CHARS) return text
        if (!initialized) ensureInit()
        val active = session ?: return text
        val ortEnv = env ?: return text
        return runCatching { infer(ortEnv, active, text) }
            .onFailure { Log.w(TAG, "ASR correction failed, keeping raw text", it) }
            .getOrDefault(text)
    }

    @Synchronized
    private fun ensureInit() {
        if (initialized) return
        initialized = true
        runCatching {
            val (modelBytes, vocabLines) = loadArtifacts() ?: return
            val map = HashMap<String, Int>(vocabLines.size * 2)
            vocabLines.forEachIndexed { idx, tok -> map.putIfAbsent(tok, idx) }
            clsId = map["[CLS]"] ?: 101
            sepId = map["[SEP]"] ?: 102
            unkId = map["[UNK]"] ?: 100
            idToToken = vocabLines
            tokenToId = map

            val ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            session = ortEnv.createSession(modelBytes, opts)
            env = ortEnv
            Log.i(TAG, "loaded ONNX ASR corrector (vocab=${vocabLines.size}, bytes=${modelBytes.size})")
        }.onFailure {
            Log.w(TAG, "ONNX ASR corrector unavailable", it)
            session = null
        }
    }

    private fun loadArtifacts(): Pair<ByteArray, List<String>>? {
        val dir = File(appContext.filesDir, "models/$MODEL_DIR")
        val diskModel = File(dir, MODEL_NAME)
        val diskVocab = File(dir, VOCAB_NAME)
        if (diskModel.isFile && diskVocab.isFile) {
            return diskModel.readBytes() to diskVocab.readLines(Charsets.UTF_8)
        }
        return runCatching {
            val m = appContext.assets.open("$MODEL_DIR/$MODEL_NAME").use { it.readBytes() }
            val v = appContext.assets.open("$MODEL_DIR/$VOCAB_NAME").bufferedReader(Charsets.UTF_8)
                .use { it.readLines() }
            m to v
        }.getOrNull()
    }

    private fun infer(ortEnv: OrtEnvironment, active: OrtSession, text: String): String {
        val seqLen = text.length + 2
        val ids = LongArray(seqLen)
        val mask = LongArray(seqLen) { 1L }
        ids[0] = clsId.toLong()
        for (i in text.indices) {
            ids[i + 1] = (tokenToId[text[i].toString()] ?: unkId).toLong()
        }
        ids[seqLen - 1] = sepId.toLong()

        val shape = longArrayOf(1L, seqLen.toLong())
        OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(ids), shape).use { idTensor ->
            OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(mask), shape).use { maskTensor ->
                active.run(mapOf("input_ids" to idTensor, "attention_mask" to maskTensor)).use { res ->
                    @Suppress("UNCHECKED_CAST")
                    val logits = (res.get(0).value as Array<Array<FloatArray>>)[0]
                    val proposals = ArrayList<AsrCorrectorGuard.ProposedEdit>()
                    for (i in text.indices) {
                        if (!AsrCorrectorGuard.isCjk(text[i])) continue
                        val origId = ids[i + 1].toInt()
                        if (origId == unkId) continue
                        val row = logits[i + 1]
                        var bestId = origId
                        var bestLogit = Float.NEGATIVE_INFINITY
                        for (vIdx in row.indices) {
                            if (row[vIdx] > bestLogit) {
                                bestLogit = row[vIdx]
                                bestId = vIdx
                            }
                        }
                        if (bestId == origId || bestId !in idToToken.indices) continue
                        val tok = idToToken[bestId]
                        if (tok.length != 1) continue
                        val (bestProb, origProb) = softmaxPair(row, bestId, origId)
                        proposals.add(
                            AsrCorrectorGuard.ProposedEdit(
                                index = i,
                                replacement = tok[0],
                                confidence = bestProb,
                                gain = bestProb - origProb,
                            ),
                        )
                    }
                    return AsrCorrectorGuard.applyEdits(text, proposals)
                }
            }
        }
    }

    private fun softmaxPair(row: FloatArray, bestId: Int, origId: Int): Pair<Float, Float> {
        var maxV = Float.NEGATIVE_INFINITY
        for (v in row) if (v > maxV) maxV = v
        var sum = 0.0
        for (v in row) sum += exp((v - maxV).toDouble())
        val pBest = (exp((row[bestId] - maxV).toDouble()) / sum).toFloat()
        val pOrig = (exp((row[origId] - maxV).toDouble()) / sum).toFloat()
        return pBest to pOrig
    }

    @Synchronized
    fun release() {
        runCatching { session?.close() }
        session = null
        initialized = false
    }

    companion object {
        private const val TAG = "FeelimeAsrCorrector"
        private const val MODEL_DIR = "asr-corrector"
        private const val MODEL_NAME = "asr-corrector.int8.onnx"
        private const val VOCAB_NAME = "vocab.txt"
        private const val MAX_CHARS = 60
    }
}
