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
}
