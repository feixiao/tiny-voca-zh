package com.fx.tinyvocazh

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.fx.tinyvocazh.engine.AudioPlayer
import com.fx.tinyvocazh.engine.TtsEngine
import com.fx.tinyvocazh.frontend.TextFrontend
import com.fx.tinyvocazh.theme.TtsTheme
import com.fx.tinyvocazh.ui.SynthesisResult
import com.fx.tinyvocazh.ui.TtsScreen
import com.fx.tinyvocazh.ui.UiPhase
import com.fx.tinyvocazh.ui.UiState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val main = Handler(Looper.getMainLooper())
    private var engine: TtsEngine? = null
    private var player: AudioPlayer? = null
    private var synthJob: Job? = null
    val ui = UiState()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        ui.text = getString(R.string.default_text)
        setContent {
            TtsTheme {
                TtsScreen(
                    ui = ui,
                    onSpeak = ::speak,
                    onReplay = ::replay,
                    onStop = ::stopAudio,
                    onVoiceChange = ::setVoice,
                    onOpenLink = ::openLink
                )
            }
        }
        loadEngine()
    }

    private fun loadEngine() {
        scope.launch {
            try {
                val e = withContext(Dispatchers.IO) {
                    TtsEngine(applicationContext) { progress, message ->
                        main.post {
                            ui.progress = progress
                            ui.statusText = message
                        }
                    }
                }
                engine = e
                ui.progress = 1f
                ui.statusText = getString(R.string.status_ready)
                ui.phase = UiPhase.Ready
                Log.i(TAG, "engine ready: sample_rate=${e.sampleRate} symbols=${e.symbolToId.size} dict=${e.dict.size}")
            } catch (t: Throwable) {
                Log.e(TAG, "engine load failed", t)
                ui.statusText = getString(R.string.status_error, t.message ?: t::class.java.simpleName)
                ui.phase = UiPhase.Error
            }
        }
    }

    fun setVoice(voice: String) {
        if (ui.voice == voice) return
        stopAudio()
        ui.voice = voice
        ui.result = null
        if (ui.phase == UiPhase.Done) {
            ui.phase = UiPhase.Ready
            ui.statusText = getString(R.string.status_ready)
        }
    }

    fun speak() {
        stopAudio()
        val e = engine ?: return
        val text = ui.text.trim()
        if (text.isEmpty()) return
        val vConfig = e.resolveVoice(ui.voice)
        val speed = ui.speed * vConfig.speedScale
        val sampleRate = e.sampleRate
        val sentences = TextFrontend.splitSentences(text)

        val p = player ?: AudioPlayer(sampleRate) {
            main.post { ui.playing = player?.isPlaying ?: false }
        }.also { player = it }
        p.begin()
        ui.playing = true
        ui.result = null
        ui.phase = UiPhase.Synthesizing
        ui.statusText = getString(R.string.status_synthesizing)

        synthJob = scope.launch(Dispatchers.Default) {
            val audioList = ArrayList<FloatArray>(sentences.size)
            var total = 0
            val t0 = System.nanoTime()
            val defaultPitchShift = vConfig.pitchShift
            val defaultPitchRange = vConfig.pitchRange
            for (s in sentences) {
                if (!coroutineContext.isActive) break
                val audio = e.synthesizeSentence(s, vConfig.voiceIdx, speed, defaultPitchShift, defaultPitchRange) ?: continue
                if (!coroutineContext.isActive) break
                audioList.add(audio)
                total += audio.size
                p.add(audio)
            }
            if (!coroutineContext.isActive) return@launch
            p.end()
            val elapsed = ((System.nanoTime() - t0) / 1e9).toFloat()
            val merged = FloatArray(total)
            var offset = 0
            for (a in audioList) {
                a.copyInto(merged, offset)
                offset += a.size
            }
            val duration = total.toFloat() / sampleRate
            val rtf = elapsed / maxOf(duration, 0.01f)
            val peak = merged.fold(0f) { m, x -> maxOf(m, kotlin.math.abs(x)) }
            Log.i(
                TAG,
                "synthesized ${audioList.size} sentences: audio=${duration}s elapsed=${elapsed}s rtf=${"%.3f".format(rtf)} peak=${"%.3f".format(peak)}"
            )
            withContext(Dispatchers.Main) {
                ui.result = SynthesisResult(merged, duration, elapsed, rtf, sampleRate)
                ui.phase = UiPhase.Done
                ui.statusText = getString(R.string.status_done)
            }
        }
    }

    fun replay() {
        synthJob?.cancel()
        synthJob = null
        val r = ui.result ?: return
        val p = player ?: return
        p.begin()
        p.add(r.audio)
        p.end()
    }

    fun stopAudio() {
        synthJob?.cancel()
        synthJob = null
        player?.stop()
        ui.playing = false
        if (ui.phase == UiPhase.Synthesizing) {
            ui.phase = UiPhase.Ready
            ui.statusText = getString(R.string.status_ready)
        }
    }

    private fun openLink(url: String) {
        try {
            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
        } catch (_: Exception) {
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        synthJob?.cancel()
        synthJob = null
        scope.cancel()
        player?.stop()
        engine?.close()
        engine = null
        player = null
    }

    companion object {
        private const val TAG = "tiny-voca-zh"
    }
}
