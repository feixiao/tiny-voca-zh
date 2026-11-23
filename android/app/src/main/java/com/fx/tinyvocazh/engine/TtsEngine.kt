package com.fx.tinyvocazh.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import com.fx.tinyvocazh.frontend.TextFrontend
import org.json.JSONObject
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * On-device synthesis engine: loads model.onnx + config.json + pinyin_dict.json
 * from assets and runs the full pipeline (same model and inputs as the web demo).
 *
 * Model inputs (weights/tiny-voca-zh.onnx):
 *   tokens int64[1,N] / stress int64[1,N] / voice int64[1]
 *   speed / pitch_shift / pitch_range float32[1]
 * Outputs: audio float32[1,samples] (24 kHz), durations int64[1,N].
 */
class TtsEngine(context: Context, private val onProgress: (Float, String) -> Unit = { _, _ -> }) : AutoCloseable {

    interface ProgressCallback {
        fun onProgress(progress: Float, message: String)
    }

    private val env = OrtEnvironment.getEnvironment()
    val config: JSONObject
    val symbolToId: Map<String, Int>
    val dict: Map<String, String>
    val session: OrtSession
    val sampleRate: Int

    init {
        onProgress(0.1f, "正在加载模型配置…")
        val cfgText = context.assets.open("config.json").bufferedReader().use { it.readText() }
        config = JSONObject(cfgText)
        val symbols = config.getJSONArray("symbols")
        symbolToId = HashMap(symbols.length())
        for (i in 0 until symbols.length()) symbolToId[symbols.getString(i)] = i

        onProgress(0.3f, "正在加载汉语拼音词典…")
        val dictJson = JSONObject(context.assets.open("pinyin_dict.json").bufferedReader().use { it.readText() })
        dict = HashMap(dictJson.length())
        val keys = dictJson.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            dict[k] = dictJson.getString(k)
        }

        onProgress(0.6f, "正在加载已训练的语音合成模型…")
        val modelBytes = context.assets.open("model.onnx").use { it.readBytes() }

        onProgress(0.9f, "正在初始化推理引擎…")
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            try {
                addXnnpack(emptyMap())
            } catch (_: Throwable) {
                // Ignore if XNNPACK is not supported on this platform
            }
        }
        session = env.createSession(modelBytes, options)
        sampleRate = config.getInt("sample_rate")
    }

    /**
     * Synthesizes one sentence. Returns a 24 kHz mono float waveform,
     * or null when the sentence carries no content (bos+eos only).
     */
    fun synthesizeSentence(
        text: String,
        voiceIdx: Int,
        speed: Float,
        pitchShift: Float,
        pitchRange: Float,
        peak: Float = PEAK
    ): FloatArray? {
        val p = TextFrontend.phonemize(text, dict, symbolToId)
        if (p.ids.size <= 2) return null
        val n = p.ids.size.toLong()
        val longIds = LongArray(p.ids.size) { p.ids[it].toLong() }
        val longStress = LongArray(p.stress.size) { p.stress[it].toLong() }
        val tensors = linkedMapOf(
            "tokens" to OnnxTensor.createTensor(env, LongBuffer.wrap(longIds), longArrayOf(1L, n)),
            "stress" to OnnxTensor.createTensor(env, LongBuffer.wrap(longStress), longArrayOf(1L, n)),
            "voice" to OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(voiceIdx.toLong())), longArrayOf(1L)),
            "speed" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(speed)), longArrayOf(1L)),
            "pitch_shift" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(pitchShift)), longArrayOf(1L)),
            "pitch_range" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(pitchRange)), longArrayOf(1L))
        )
        return try {
            val results = session.run(tensors)
            try {
                val audioTensor = results.get("audio").orElse(null) as? OnnxTensor ?: return null
                val buf = audioTensor.floatBuffer
                val audio = FloatArray(buf.remaining())
                buf.get(audio)
                limitPeak(audio, peak)
            } finally {
                results.close()
            }
        } finally {
            tensors.values.forEach { it.close() }
        }
    }

    data class VoiceConfig(
        val voiceIdx: Int,
        val speedScale: Float = 1.0f,
        val pitchShift: Float = 0.0f,
        val pitchRange: Float = 1.0f
    )

    /** Resolves voice profile parameters (speaker slot, speed scale, pitch shift & range). */
    fun resolveVoice(voice: String): VoiceConfig = Companion.resolveVoice(voice)

    /** Maps a voice name to speaker slot index: F1/F2/F3 -> 0, M1/M2 -> 1. */
    fun voiceIndex(voice: String): Int = resolveVoice(voice).voiceIdx

    override fun close() {
        session.close()
        env.close()
    }

    companion object {
        const val PEAK = 0.99f

        /** Scales down waveform when loudest sample exceeds peak to prevent clipping. */
        fun limitPeak(audio: FloatArray, peak: Float = PEAK): FloatArray {
            var loudest = 0f
            for (x in audio) {
                val a = kotlin.math.abs(x)
                if (a > loudest) loudest = a
            }
            if (loudest > peak && loudest > 0f) {
                val scale = peak / loudest
                for (i in audio.indices) {
                    audio[i] *= scale
                }
            }
            return audio
        }

        /** Resolves voice profile parameters (speaker slot, speed scale, pitch shift & range). */
        fun resolveVoice(voice: String): VoiceConfig {
            return when (voice.trim().uppercase()) {
                "F1", "FEMALE", "F", "SERENA", "标准女声", "女声" -> VoiceConfig(voiceIdx = 0, pitchShift = -0.0265f)
                "M1", "MALE", "M", "UNCLE_FU", "标准男声", "男声" -> VoiceConfig(voiceIdx = 1, pitchShift = 0.0710f)
                "F2", "YUJIE", "VIVIAN", "ELENA", "御姐", "御姐音" -> VoiceConfig(voiceIdx = 0, speedScale = 0.985f, pitchShift = -0.3036f, pitchRange = 0.95f)
                "F3", "SHAONV", "MIA", "ANNA", "少女", "少女音" -> VoiceConfig(voiceIdx = 0, speedScale = 1.03f, pitchShift = 0.1165f, pitchRange = 1.20f)
                "M2" -> VoiceConfig(voiceIdx = 1)
                else -> VoiceConfig(voiceIdx = 0, pitchShift = -0.0265f) // F1 standard female fallback
            }
        }
    }
}
