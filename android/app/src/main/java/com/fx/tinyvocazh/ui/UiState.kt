package com.fx.tinyvocazh.ui

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

/** One completed synthesis: merged 24 kHz mono waveform + stats. */
data class SynthesisResult(
    val audio: FloatArray,
    val duration: Float,
    val elapsed: Float,
    val rtf: Float,
    val sampleRate: Int
)

enum class UiPhase { Loading, Ready, Synthesizing, Done, Error }

class UiState {
    var phase by mutableStateOf(UiPhase.Loading)
    var statusText by mutableStateOf("正在加载语音模型与拼音引擎…")
    var progress by mutableStateOf(0f)
    var text by mutableStateOf("")
    var voice by mutableStateOf("F1")
    var speed by mutableStateOf(1.0f)
    var result by mutableStateOf<SynthesisResult?>(null)
    var playing by mutableStateOf(false)
}
