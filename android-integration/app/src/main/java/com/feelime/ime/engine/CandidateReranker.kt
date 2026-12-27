package com.feelime.ime.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.io.File
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.math.ln

/**
 * 拼音/双拼/T9 候选上下文重排接口。
 *
 * 契约：
 * - 返回列表必须是 [candidates] 的严格置换（不增删、不篡改 [Candidate.id]），
 *   确保 [RimeTextEngine] 的 `shownCandidates[id] -> absoluteIndex` 寻址绝对不漂移。
 * - 模型未落地或推理异常时必须静默原样返回 [candidates]。
 */
interface CandidateReranker {
    val isAvailable: Boolean
    fun rerank(contextBeforeCursor: String, candidates: List<Candidate>): List<Candidate>
}

/** 纯 Kotlin 打分接口（便于 JVM 单测脱离 ONNX Runtime 验证重排护栏与词表编码）。 */
interface CandidateLmScorer {
    /**
     * 对一组 `(prefixIds, candidateIds)` 序列批量计算候选段的长度归一化对数概率均值。
     * 返回长度必须与 [batchSequences] 一致；失败可返回 null 触发静默降级。
     */
    fun scoreBatch(batchSequences: List<IntArray>, candStarts: IntArray, candLens: IntArray): FloatArray?
}

/** 与 `scripts/ml-train/reranker/extract_vocab.py` 逐 token 对齐的字符词表。 */
class RerankerVocab(tokens: List<String>) {
    private val tok2id: HashMap<String, Int> = HashMap<String, Int>(tokens.size * 2).apply {
        tokens.forEachIndexed { idx, tok -> putIfAbsent(tok, idx) }
    }
    val size: Int = tokens.size

    fun encodeId(ch: Char): Int = tok2id[ch.toString()] ?: UNK_ID

    /**
     * 编码单条 `[<bos>] + tail(context) + candidate`，保证总长 <= [maxSeqLen]。
     * 返回 `(ids, candStart, candLen)`。
     */
    fun encodePair(
        contextBeforeCursor: String,
        candidateText: String,
        maxPrefixChars: Int = MAX_PREFIX_CHARS,
        maxCandChars: Int = MAX_CAND_CHARS,
        maxSeqLen: Int = MAX_SEQ_LEN,
    ): Triple<IntArray, Int, Int> {
        val cand = if (candidateText.length > maxCandChars) {
            candidateText.substring(0, maxCandChars)
        } else {
            candidateText
        }
        val availPrefix = minOf(maxPrefixChars, (maxSeqLen - 1 - cand.length).coerceAtLeast(0))
        val prefix = if (contextBeforeCursor.length > availPrefix) {
            contextBeforeCursor.substring(contextBeforeCursor.length - availPrefix)
        } else {
            contextBeforeCursor
        }
        val ids = IntArray(1 + prefix.length + cand.length)
        ids[0] = BOS_ID
        for (i in prefix.indices) {
            ids[1 + i] = encodeId(prefix[i])
        }
        val candStart = 1 + prefix.length
        for (i in cand.indices) {
            ids[candStart + i] = encodeId(cand[i])
        }
        return Triple(ids, candStart, cand.length)
    }

    companion object {
        const val PAD_ID = 0
        const val UNK_ID = 1
        const val BOS_ID = 2
        const val EOS_ID = 3
        const val MAX_PREFIX_CHARS = 24
        const val MAX_CAND_CHARS = 16
        const val MAX_SEQ_LEN = 64

        fun parse(lines: Sequence<String>): RerankerVocab =
            RerankerVocab(lines.map { it.trimEnd('\r') }.toList())
    }
}

/**
 * 纯 Kotlin 候选重排核心逻辑（可直接在 JVM 单测覆盖）。
 *
 * 融合公式：
 *   `combined(i) = (1 - lmWeight) * prior(rank_i) + lmWeight * lmLogProb(i)`
 * 其中 `prior(rank_i) = -rank_i * rankDecay` 保留 Rime 词频与用户自造词先验。
 * 首位保护：只有当非首位候选的综合得分比原首位高出至少 [promoteMargin] 时才调换首位，
 * 避免上下文弱信号导致候选栏抖动。
 */
class CandidateRerankerCore(
    private val vocab: RerankerVocab,
    private val scorer: CandidateLmScorer,
    private val maxCandidates: Int = 8,
    private val lmWeight: Float = 0.65f,
    private val rankDecay: Float = 0.35f,
    private val promoteMargin: Float = 0.30f,
) : CandidateReranker {

    override val isAvailable: Boolean = true

    override fun rerank(contextBeforeCursor: String, candidates: List<Candidate>): List<Candidate> {
        if (candidates.size < 2) return candidates
        val headCount = minOf(candidates.size, maxCandidates)
        val head = candidates.subList(0, headCount)

        val seqs = ArrayList<IntArray>(headCount)
        val starts = IntArray(headCount)
        val lens = IntArray(headCount)
        for (i in head.indices) {
            val (ids, st, len) = vocab.encodePair(contextBeforeCursor, head[i].text)
            if (len <= 0) return candidates
            seqs.add(ids)
            starts[i] = st
            lens[i] = len
        }

        val lmScores = scorer.scoreBatch(seqs, starts, lens) ?: return candidates
        if (lmScores.size != headCount) return candidates

        val combined = FloatArray(headCount) { idx ->
            val prior = -idx * rankDecay
            (1f - lmWeight) * prior + lmWeight * lmScores[idx]
        }

        val order = (0 until headCount).sortedWith(
            compareByDescending<Int> { combined[it] }.thenBy { it },
        ).toMutableList()

        // 首位保护：若新首位未显著超过原首位（0），则维持原首位不动，仅重排后续候选。
        val bestIdx = order[0]
        if (bestIdx != 0 && (combined[bestIdx] - combined[0]) < promoteMargin) {
            order.remove(0)
            order.add(0, 0)
        }

        val result = ArrayList<Candidate>(candidates.size)
        for (idx in order) result.add(head[idx])
        for (i in headCount until candidates.size) result.add(candidates[i])
        return result
    }
}

/**
 * 基于 `onnxruntime-android:1.27.0` 的端侧 INT8 ONNX 候选重排器。
 *
 * 模型查找优先级：
 * 1. `filesDir/models/reranker/{reranker.int8.onnx, vocab.txt}`（ModelStore / adb 推送）
 * 2. `assets/reranker/{reranker.int8.onnx, vocab.txt}`（开发/内置构建）
 * 缺失时静默降级（[isAvailable] == false），不抛异常、不阻塞主线程。
 */
class OnnxCandidateReranker private constructor(
    private val context: Context,
) : CandidateReranker {

    private val appContext = context.applicationContext
    @Volatile private var core: CandidateRerankerCore? = null
    @Volatile private var initialized = false
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null

    override val isAvailable: Boolean
        get() {
            if (!initialized) ensureInit()
            return core != null
        }

    override fun rerank(contextBeforeCursor: String, candidates: List<Candidate>): List<Candidate> {
        if (candidates.size < 2) return candidates
        if (!initialized) ensureInit()
        val active = core ?: return candidates
        return runCatching { active.rerank(contextBeforeCursor, candidates) }
            .onFailure { Log.w(TAG, "rerank failed, falling back to Rime order", it) }
            .getOrDefault(candidates)
    }

    @Synchronized
    private fun ensureInit() {
        if (initialized) return
        initialized = true
        runCatching {
            val (modelBytes, vocabLines) = loadArtifacts() ?: return
            val vocab = RerankerVocab.parse(vocabLines.asSequence())
            val ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val ortSession = ortEnv.createSession(modelBytes, opts)
            env = ortEnv
            session = ortSession
            core = CandidateRerankerCore(
                vocab = vocab,
                scorer = OrtBatchScorer(ortEnv, ortSession),
            )
            Log.i(TAG, "loaded ONNX reranker (vocab=${vocab.size}, bytes=${modelBytes.size})")
        }.onFailure {
            Log.w(TAG, "ONNX reranker unavailable, staying disabled", it)
            core = null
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

    @Synchronized
    fun release() {
        runCatching { session?.close() }
        session = null
        core = null
        initialized = false
    }

    private class OrtBatchScorer(
        private val env: OrtEnvironment,
        private val session: OrtSession,
    ) : CandidateLmScorer {
        override fun scoreBatch(
            batchSequences: List<IntArray>,
            candStarts: IntArray,
            candLens: IntArray,
        ): FloatArray? {
            val batch = batchSequences.size
            val maxLen = batchSequences.maxOfOrNull { it.size } ?: return null
            if (maxLen < 2) return null

            val flat = LongArray(batch * maxLen) { RerankerVocab.PAD_ID.toLong() }
            for (b in 0 until batch) {
                val seq = batchSequences[b]
                val base = b * maxLen
                for (t in seq.indices) {
                    flat[base + t] = seq[t].toLong()
                }
            }

            OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(flat),
                longArrayOf(batch.toLong(), maxLen.toLong()),
            ).use { inputTensor ->
                session.run(mapOf("input_ids" to inputTensor)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    val logits = result.get(0).value as Array<Array<FloatArray>>
                    val scores = FloatArray(batch)
                    for (b in 0 until batch) {
                        val seq = batchSequences[b]
                        val st = candStarts[b]
                        val clen = candLens[b]
                        var sumLp = 0.0
                        for (j in 0 until clen) {
                            val pos = st + j
                            val targetId = seq[pos]
                            val row = logits[b][pos - 1]
                            sumLp += logSoftmaxAt(row, targetId)
                        }
                        scores[b] = (sumLp / clen.coerceAtLeast(1)).toFloat()
                    }
                    return scores
                }
            }
        }

        private fun logSoftmaxAt(logits: FloatArray, targetId: Int): Double {
            if (targetId !in logits.indices) return -12.0
            var maxVal = Float.NEGATIVE_INFINITY
            for (v in logits) {
                if (v > maxVal) maxVal = v
            }
            var sumExp = 0.0
            for (v in logits) {
                sumExp += exp((v - maxVal).toDouble())
            }
            return (logits[targetId] - maxVal).toDouble() - ln(sumExp)
        }
    }

    companion object {
        private const val TAG = "FeelimeReranker"
        private const val MODEL_DIR = "reranker"
        private const val MODEL_NAME = "reranker.int8.onnx"
        private const val VOCAB_NAME = "vocab.txt"

        @Volatile private var instance: OnnxCandidateReranker? = null

        fun shared(context: Context): OnnxCandidateReranker =
            instance ?: synchronized(this) {
                instance ?: OnnxCandidateReranker(context.applicationContext).also { instance = it }
            }
    }
}
