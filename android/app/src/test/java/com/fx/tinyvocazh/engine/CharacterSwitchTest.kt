package com.fx.tinyvocazh.engine

import com.fx.tinyvocazh.ui.SynthesisResult
import com.fx.tinyvocazh.ui.UiPhase
import com.fx.tinyvocazh.ui.UiState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CharacterSwitchTest {

    @Test
    fun voiceSwitchingStopsPlaybackAndClearsStaleResult() {
        val ui = UiState()
        ui.voice = "F1"
        ui.phase = UiPhase.Done
        ui.playing = true
        ui.result = SynthesisResult(FloatArray(100), 1.0f, 0.2f, 0.2f, 24000)

        var stopped = false
        val player = AudioPlayer(
            sampleRate = 24000,
            sinkFactory = { AudioPlayerTest.MockAudioSink() },
            onStateChange = {}
        )
        player.begin()
        player.add(FloatArray(1000) { 1.0f })

        fun onVoiceChange(newVoice: String) {
            if (ui.voice == newVoice) return
            player.stop()
            stopped = true
            ui.playing = false
            ui.voice = newVoice
            ui.result = null
            if (ui.phase == UiPhase.Done) {
                ui.phase = UiPhase.Ready
            }
        }

        onVoiceChange("M1")

        assertTrue("AudioPlayer must be stopped", stopped)
        assertFalse("Player must not report playing", player.isPlaying)
        assertFalse("ui.playing must be false", ui.playing)
        assertEquals("M1", ui.voice)
        assertNull("Old synthesis result must be discarded", ui.result)
        assertEquals(UiPhase.Ready, ui.phase)
    }

    @Test
    fun voiceSwitchingSameVoiceIsNoOp() {
        val ui = UiState()
        ui.voice = "F1"
        ui.playing = true
        var stopped = false

        fun onVoiceChange(newVoice: String) {
            if (ui.voice == newVoice) return
            stopped = true
        }

        onVoiceChange("F1")
        assertFalse(stopped)
        assertTrue(ui.playing)
    }

    @Test
    fun voiceSwitchingToF2AndF3() {
        val ui = UiState()
        ui.voice = "F1"
        fun onVoiceChange(newVoice: String) {
            ui.voice = newVoice
        }
        onVoiceChange("F2")
        assertEquals("F2", ui.voice)
        onVoiceChange("F3")
        assertEquals("F3", ui.voice)
    }
    @Test
    fun exampleSelectionSwitchesVoiceToF2AndF3() {
        val ui = UiState()
        ui.voice = "F1"
        ui.text = "初始文本"
        fun selectExample(text: String, voice: String? = null) {
            ui.text = text
            if (voice != null) ui.voice = voice
        }
        selectExample("职场如战场，决策需要理智与远见。", voice = "F2")
        assertEquals("F2", ui.voice)
        assertEquals("职场如战场，决策需要理智与远见。", ui.text)

        selectExample("今天天气真好呀，阳光明媚！", voice = "F3")
        assertEquals("F3", ui.voice)
        assertEquals("今天天气真好呀，阳光明媚！", ui.text)
    }


    @Test
    fun resolveVoiceProfilesAndAliases() {
        // F1 (Standard female)
        val f1 = TtsEngine.resolveVoice("F1")
        assertEquals(0, f1.voiceIdx)
        assertEquals(-0.0265f, f1.pitchShift, 1e-4f)
        assertEquals(1.0f, f1.speedScale, 1e-4f)
        assertEquals(1.0f, f1.pitchRange, 1e-4f)

        val femaleAlias = TtsEngine.resolveVoice("标准女声")
        assertEquals(f1, femaleAlias)

        // M1 (Standard male)
        val m1 = TtsEngine.resolveVoice("M1")
        assertEquals(1, m1.voiceIdx)
        assertEquals(0.0710f, m1.pitchShift, 1e-4f)
        val maleAlias = TtsEngine.resolveVoice("标准男声")
        assertEquals(m1, maleAlias)

        // F2 (Mature female / 御姐音)
        val f2 = TtsEngine.resolveVoice("F2")
        assertEquals(0, f2.voiceIdx)
        assertEquals(0.985f, f2.speedScale, 1e-4f)
        assertEquals(-0.3036f, f2.pitchShift, 1e-4f)
        assertEquals(0.95f, f2.pitchRange, 1e-4f)

        val yujieAlias = TtsEngine.resolveVoice("御姐音")
        assertEquals(f2, yujieAlias)
        val vivianAlias = TtsEngine.resolveVoice("vivian")
        assertEquals(f2, vivianAlias)

        // F3 (Young girl / 少女音)
        val f3 = TtsEngine.resolveVoice("F3")
        assertEquals(0, f3.voiceIdx)
        assertEquals(1.03f, f3.speedScale, 1e-4f)
        assertEquals(0.1165f, f3.pitchShift, 1e-4f)
        assertEquals(1.20f, f3.pitchRange, 1e-4f)

        val shaonvAlias = TtsEngine.resolveVoice("少女音")
        assertEquals(f3, shaonvAlias)
        val miaAlias = TtsEngine.resolveVoice("mia")
        assertEquals(f3, miaAlias)

        // M2 fallback to male speaker slot 1
        val m2 = TtsEngine.resolveVoice("M2")
        assertEquals(1, m2.voiceIdx)

        // Unknown voice fallback to standard female F1
        val unknown = TtsEngine.resolveVoice("UNKNOWN_SPEAKER")
        assertEquals(f1, unknown)
    }
}
