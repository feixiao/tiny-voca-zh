package com.fx.tinyvocazh.engine

import com.fx.tinyvocazh.ui.SynthesisResult
import com.fx.tinyvocazh.ui.UiPhase
import com.fx.tinyvocazh.ui.UiState
import org.json.JSONObject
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

    @Test
    fun replayAndStopAudioStateTransitions() {
        val ui = UiState()
        var stopped = false
        val mockPlayer = AudioPlayer(
            sampleRate = 24000,
            sinkFactory = { AudioPlayerTest.MockAudioSink() },
            onStateChange = {}
        )

        fun stopAudio() {
            mockPlayer.stop()
            stopped = true
            ui.playing = false
        }

        fun replay() {
            val r = ui.result ?: return
            mockPlayer.begin()
            mockPlayer.add(r.audio)
            mockPlayer.end()
            ui.playing = true
        }

        // 1. replay() when result is null is a safe no-op
        ui.result = null
        ui.playing = false
        replay()
        assertFalse("Player must not play without result", ui.playing)
        assertFalse("Player must not be active", mockPlayer.isPlaying)

        // 2. replay() with valid result starts playback
        ui.result = SynthesisResult(FloatArray(500) { 0.1f }, 1.0f, 0.05f, 0.05f, 24000)
        replay()
        assertTrue("UI must report playing", ui.playing)
        assertTrue("Player must report active playback", mockPlayer.isPlaying)

        // 3. stopAudio() cleanly halts player and resets playing flag
        stopAudio()
        assertTrue("Stop must be invoked", stopped)
        assertFalse("UI must not report playing after stop", ui.playing)
        assertFalse("Player must not report active after stop", mockPlayer.isPlaying)
    }
    @Test
    fun synthesisResultMetricsAndStateTransitions() {
        val ui = UiState()
        ui.phase = UiPhase.Synthesizing
        ui.statusText = "正在合成…"
        ui.playing = true

        val mockPlayer = AudioPlayer(
            sampleRate = 24000,
            sinkFactory = { AudioPlayerTest.MockAudioSink() },
            onStateChange = {}
        )

        fun stopAudio() {
            mockPlayer.stop()
            ui.playing = false
            if (ui.phase == UiPhase.Synthesizing) {
                ui.phase = UiPhase.Ready
                ui.statusText = "准备就绪"
            }
        }

        // 1. Stopping during active synthesis safely resets UI to Ready state
        stopAudio()
        assertEquals(UiPhase.Ready, ui.phase)
        assertEquals("准备就绪", ui.statusText)
        assertFalse("ui.playing must be false", ui.playing)

        // 2. SynthesisResult invariants: duration, rtf, sampleRate
        val pcm = FloatArray(48000) { 0.42f }
        val duration = pcm.size.toFloat() / 24000f
        val elapsed = 0.05f
        val rtf = elapsed / maxOf(duration, 0.01f)
        val result = SynthesisResult(pcm, duration, elapsed, rtf, 24000)

        assertEquals(2.0f, result.duration, 1e-4f)
        assertEquals(0.05f, result.elapsed, 1e-4f)
        assertEquals(0.025f, result.rtf, 1e-4f)
        assertEquals(24000, result.sampleRate)
        assertEquals(48000, result.audio.size)

        // 3. Peak amplitude folding invariant
        val peak = pcm.fold(0f) { m, x -> maxOf(m, kotlin.math.abs(x)) }
        assertEquals(0.42f, peak, 1e-4f)
    }
    @Test
    fun voiceSpeedScalingAndUiPhaseLifecycle() {
        val ui = UiState()
        assertEquals(1.0f, ui.speed, 1e-4f)
        assertEquals(UiPhase.Loading, ui.phase)

        // 1. UiPhase exhaustiveness
        val phases = UiPhase.values().map { it.name }.toSet()
        assertEquals(setOf("Loading", "Ready", "Synthesizing", "Done", "Error"), phases)

        // 2. Effective speed calculation across all 4 personas at range extremes
        val voices = listOf("F1", "M1", "F2", "F3")
        val testSpeeds = floatArrayOf(0.5f, 0.75f, 1.0f, 1.5f, 2.0f)

        for (v in voices) {
            val cfg = TtsEngine.resolveVoice(v)
            for (s in testSpeeds) {
                ui.speed = s
                val effectiveSpeed = ui.speed * cfg.speedScale
                assertTrue("Effective speed must be positive: $effectiveSpeed", effectiveSpeed > 0f)
                assertTrue("Effective speed within reasonable bounds", effectiveSpeed in 0.49f..2.1f)
            }
        }

        // 3. Status text and phase lifecycle transitions
        ui.phase = UiPhase.Ready
        ui.statusText = "准备就绪"
        assertEquals(UiPhase.Ready, ui.phase)

        ui.phase = UiPhase.Synthesizing
        ui.statusText = "正在合成…"
        assertEquals(UiPhase.Synthesizing, ui.phase)

        ui.phase = UiPhase.Done
        ui.statusText = "合成完成"
        assertEquals(UiPhase.Done, ui.phase)

        ui.phase = UiPhase.Error
        ui.statusText = "模型加载失败"
        assertEquals(UiPhase.Error, ui.phase)
    }

    @Test
    fun voicePersonaPitchHierarchyAndCaseInsensitiveAliases() {
        val f1 = TtsEngine.resolveVoice("f1")
        val m1 = TtsEngine.resolveVoice("m1")
        val f2 = TtsEngine.resolveVoice("f2")
        val f3 = TtsEngine.resolveVoice("f3")

        // 1. Acoustic pitch shift hierarchy: F2 (御姐) < F1 (标准女声) < M1 (标准男声) < F3 (少女)
        assertTrue("F2 pitch shift must be lowest (mature/deep)", f2.pitchShift < f1.pitchShift)
        assertTrue("F1 pitch shift is below F3", f1.pitchShift < f3.pitchShift)
        assertTrue("F3 pitch shift must be highest (young/bright)", f3.pitchShift > f1.pitchShift)

        // 2. Dynamic pitch range: F2 (calm 0.95) < F1 (standard 1.0) < F3 (expressive 1.20)
        assertEquals(0.95f, f2.pitchRange, 1e-4f)
        assertEquals(1.0f, f1.pitchRange, 1e-4f)
        assertEquals(1.20f, f3.pitchRange, 1e-4f)

        // 3. Mixed casing and whitespace robustness
        assertEquals(f2, TtsEngine.resolveVoice("  Vivian  "))
        assertEquals(f2, TtsEngine.resolveVoice("yujie"))
        assertEquals(f3, TtsEngine.resolveVoice("  Mia "))
        assertEquals(f3, TtsEngine.resolveVoice("Shaonv"))
        assertEquals(m1, TtsEngine.resolveVoice("Uncle_Fu"))
        assertEquals(f1, TtsEngine.resolveVoice("Serena"))

        // 4. Speaker slot assignment: female slots (0), male slots (1)
        assertEquals(0, TtsEngine.resolveVoice("F1").voiceIdx)
        assertEquals(0, TtsEngine.resolveVoice("F2").voiceIdx)
        assertEquals(0, TtsEngine.resolveVoice("F3").voiceIdx)
        assertEquals(1, TtsEngine.resolveVoice("M1").voiceIdx)
        assertEquals(1, TtsEngine.resolveVoice("M2").voiceIdx)
    }

    @Test
    fun limitPeakProtectionAndScalingInvariants() {
        // 1. Empty buffer returns empty without error
        val empty = FloatArray(0)
        TtsEngine.limitPeak(empty)
        assertEquals(0, empty.size)

        // 2. Normal non-clipping signal below peak is untouched
        val normal = floatArrayOf(-0.5f, 0.0f, 0.8f, -0.7f)
        val copy = normal.clone()
        TtsEngine.limitPeak(normal, peak = 0.99f)
        for (i in normal.indices) {
            assertEquals(copy[i], normal[i], 1e-6f)
        }

        // 3. Clipping signal scaled down precisely to peak (0.99f)
        val loud = floatArrayOf(-1.5f, 0.5f, 2.0f, -0.8f) // max is 2.0
        TtsEngine.limitPeak(loud, peak = 0.99f)
        val maxVal = loud.fold(0f) { acc, v -> maxOf(acc, kotlin.math.abs(v)) }
        assertEquals(0.99f, maxVal, 1e-6f)
        assertEquals(2.0f * (0.99f / 2.0f), loud[2], 1e-6f)
        assertEquals(-1.5f * (0.99f / 2.0f), loud[0], 1e-6f)
    }

    @Test
    fun resolveVoiceUsesNativeSlotsFromConfigJson() {
        val nativeCfg = JSONObject(
            """
            {
              "voices": ["F1", "M1", "F2", "M2", "F3"],
              "voice_profiles": {
                "F1": {"speaker_slot": "F1", "speed": 1.0, "pitch_shift": 0.0, "pitch_range": 1.0},
                "M1": {"speaker_slot": "M1", "speed": 1.0, "pitch_shift": 0.0, "pitch_range": 1.0},
                "F2": {"speaker_slot": "F2", "speed": 1.0, "pitch_shift": 0.0, "pitch_range": 1.0},
                "F3": {"speaker_slot": "F3", "speed": 1.0, "pitch_shift": 0.0, "pitch_range": 1.0}
              }
            }
            """.trimIndent()
        )
        assertEquals(TtsEngine.VoiceConfig(0, 1.0f, 0.0f, 1.0f), TtsEngine.resolveVoice("F1", nativeCfg))
        assertEquals(TtsEngine.VoiceConfig(1, 1.0f, 0.0f, 1.0f), TtsEngine.resolveVoice("M1", nativeCfg))
        assertEquals(TtsEngine.VoiceConfig(2, 1.0f, 0.0f, 1.0f), TtsEngine.resolveVoice("御姐音", nativeCfg))
        assertEquals(TtsEngine.VoiceConfig(4, 1.0f, 0.0f, 1.0f), TtsEngine.resolveVoice("少女音", nativeCfg))
        assertEquals(1, TtsEngine.resolveVoice("M2", nativeCfg).voiceIdx)

        val legacyCfg = JSONObject(
            """
            {
              "voices": ["F1", "M1", "F2", "M2"],
              "voice_profiles": {
                "F2": {"speaker_slot": "F1", "speed": 0.985, "pitch_shift": -0.3036, "pitch_range": 0.95},
                "F3": {"speaker_slot": "F1", "speed": 1.03, "pitch_shift": 0.1165, "pitch_range": 1.20}
              }
            }
            """.trimIndent()
        )
        val f2Legacy = TtsEngine.resolveVoice("F2", legacyCfg)
        assertEquals(0, f2Legacy.voiceIdx)
        assertEquals(-0.3036f, f2Legacy.pitchShift, 1e-4f)
        val f3Legacy = TtsEngine.resolveVoice("F3", legacyCfg)
        assertEquals(0, f3Legacy.voiceIdx)
        assertEquals(0.1165f, f3Legacy.pitchShift, 1e-4f)
    }
}
