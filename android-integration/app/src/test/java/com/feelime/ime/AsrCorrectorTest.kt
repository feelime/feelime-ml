package com.feelime.ime

import org.junit.Assert.assertEquals
import org.junit.Test

class AsrCorrectorTest {

    @Test
    fun appliesHighConfidenceCjkHomophoneCorrection() {
        val raw = "明天我去公私开会"
        val out = AsrCorrectorGuard.applyEdits(
            raw,
            listOf(AsrCorrectorGuard.ProposedEdit(index = 5, replacement = '司', confidence = 0.94f, gain = 0.72f)),
        )
        assertEquals("明天我去公司开会", out)
    }

    @Test
    fun rejectsLowConfidenceOrSmallGainEdits() {
        val raw = "明天我去公司开会"
        val out = AsrCorrectorGuard.applyEdits(
            raw,
            listOf(
                AsrCorrectorGuard.ProposedEdit(index = 4, replacement = '工', confidence = 0.70f, gain = 0.40f),
                AsrCorrectorGuard.ProposedEdit(index = 5, replacement = '私', confidence = 0.90f, gain = 0.20f),
            ),
        )
        assertEquals(raw, out)
    }

    @Test
    fun neverModifiesDigitsOrAscii() {
        val raw = "2026年OK测试"
        val out = AsrCorrectorGuard.applyEdits(
            raw,
            listOf(
                AsrCorrectorGuard.ProposedEdit(index = 0, replacement = '二', confidence = 0.99f, gain = 0.99f),
                AsrCorrectorGuard.ProposedEdit(index = 5, replacement = '好', confidence = 0.99f, gain = 0.99f),
            ),
        )
        assertEquals(raw, out)
    }

    @Test
    fun capsMaxEditsToTopGainProposals() {
        val raw = "一二三四五"
        val out = AsrCorrectorGuard.applyEdits(
            raw,
            listOf(
                AsrCorrectorGuard.ProposedEdit(0, '甲', 0.95f, 0.50f),
                AsrCorrectorGuard.ProposedEdit(1, '乙', 0.96f, 0.90f),
                AsrCorrectorGuard.ProposedEdit(2, '丙', 0.95f, 0.70f),
                AsrCorrectorGuard.ProposedEdit(3, '丁', 0.95f, 0.80f),
            ),
            maxEdits = 2,
        )
        // 只保留 gain 最高的 1 (0.90) 与 3 (0.80)
        assertEquals("一乙三丁五", out)
    }
}
