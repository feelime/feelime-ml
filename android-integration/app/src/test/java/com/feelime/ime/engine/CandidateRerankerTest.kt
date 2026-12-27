package com.feelime.ime.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class CandidateRerankerTest {

    private fun testVocab(): RerankerVocab = RerankerVocab(
        listOf("<pad>", "<unk>", "<bos>", "<eos>", "我", "去", "银", "行", "很", "多", "公", "司", "工", "资"),
    )

    @Test
    fun vocabEncodesPrefixAndCandidateWithExactAlignment() {
        val vocab = testVocab()
        val (ids, start, len) = vocab.encodePair("我去", "银行")
        // [<bos>=2, 我=4, 去=5, 银=6, 行=7]
        assertArrayEquals(intArrayOf(2, 4, 5, 6, 7), ids)
        assertEquals(3, start)
        assertEquals(2, len)
    }

    @Test
    fun vocabTruncatesLongPrefixFromLeft() {
        val vocab = testVocab()
        val longPrefix = "我".repeat(40)
        val (ids, start, len) = vocab.encodePair(longPrefix, "公司", maxPrefixChars = 10, maxCandChars = 4, maxSeqLen = 64)
        assertEquals(1 + 10 + 2, ids.size)
        assertEquals(11, start)
        assertEquals(2, len)
        assertEquals(RerankerVocab.BOS_ID, ids[0])
    }

    @Test
    fun rerankerPromotesStronglyPreferredHomophoneAndPreservesIds() {
        val vocab = testVocab()
        val scorer = object : CandidateLmScorer {
            override fun scoreBatch(
                batchSequences: List<IntArray>,
                candStarts: IntArray,
                candLens: IntArray,
            ): FloatArray = floatArrayOf(-4.5f, -0.8f, -3.2f)
        }
        val reranker = CandidateRerankerCore(vocab, scorer)
        val cands = listOf(
            Candidate("id-0", "工资"),
            Candidate("id-1", "公司"),
            Candidate("id-2", "银行"),
        )
        val out = reranker.rerank("我去", cands)
        assertEquals(listOf("id-1", "id-2", "id-0"), out.map { it.id })
        assertEquals(listOf("公司", "银行", "工资"), out.map { it.text })
    }

    @Test
    fun rerankerProtectsTopCandidateWhenMarginTooSmall() {
        val vocab = testVocab()
        val scorer = object : CandidateLmScorer {
            override fun scoreBatch(
                batchSequences: List<IntArray>,
                candStarts: IntArray,
                candLens: IntArray,
            ): FloatArray = floatArrayOf(-1.5f, -1.25f) // 差距不足以越过 promoteMargin=0.30
        }
        val reranker = CandidateRerankerCore(vocab, scorer, promoteMargin = 0.30f)
        val cands = listOf(
            Candidate("id-0", "公司"),
            Candidate("id-1", "工资"),
        )
        val out = reranker.rerank("我去", cands)
        assertEquals(listOf("id-0", "id-1"), out.map { it.id })
    }

    @Test
    fun rerankerDegradesGracefullyWhenScorerReturnsNull() {
        val vocab = testVocab()
        val scorer = object : CandidateLmScorer {
            override fun scoreBatch(
                batchSequences: List<IntArray>,
                candStarts: IntArray,
                candLens: IntArray,
            ): FloatArray? = null
        }
        val reranker = CandidateRerankerCore(vocab, scorer)
        val cands = listOf(Candidate("id-0", "公司"), Candidate("id-1", "工资"))
        assertEquals(cands, reranker.rerank("我去", cands))
    }

    @Test
    fun rerankerOnlyPermutesHeadAndKeepsTailIntact() {
        val vocab = testVocab()
        val scorer = object : CandidateLmScorer {
            override fun scoreBatch(
                batchSequences: List<IntArray>,
                candStarts: IntArray,
                candLens: IntArray,
            ): FloatArray = floatArrayOf(-5.0f, -0.5f)
        }
        val reranker = CandidateRerankerCore(vocab, scorer, maxCandidates = 2)
        val cands = listOf(
            Candidate("id-0", "工资"),
            Candidate("id-1", "公司"),
            Candidate("id-2", "银行"),
            Candidate("id-3", "很多"),
        )
        val out = reranker.rerank("我去", cands)
        assertEquals(listOf("id-1", "id-0", "id-2", "id-3"), out.map { it.id })
    }
}
