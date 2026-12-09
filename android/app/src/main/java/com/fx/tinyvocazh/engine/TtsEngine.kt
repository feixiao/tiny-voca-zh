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

    /** Resolves voice profile parameters using loaded config.json (native slots or legacy fallback). */
    fun resolveVoice(voice: String): VoiceConfig = Companion.resolveVoice(voice, config)

    /** Maps a voice name to its active speaker slot index in the loaded model. */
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

        private fun canonicalVoice(voice: String, config: JSONObject?): String {
            val raw = voice.trim().uppercase()
            val aliases = config?.optJSONObject("voice_aliases")
            if (aliases != null && aliases.has(raw)) {
                val mapped = aliases.optString(raw, "")
                if (mapped.isNotEmpty()) return mapped
            }
            return when (raw) {
                "F1", "FEMALE", "F", "SERENA", "标准女声", "女声" -> "F1"
                "M1", "MALE", "M", "UNCLE_FU", "标准男声", "男声" -> "M1"
                "F2", "YUJIE", "VIVIAN", "ELENA", "御姐", "御姐音" -> "F2"
                "F3", "SHAONV", "MIA", "ANNA", "少女", "少女音" -> "F3"
                "M2" -> "M2"
                else -> "F1"
            }
        }

        private fun speakerIndex(slot: String, config: JSONObject?): Int {
            val voices = config?.optJSONArray("voices")
            if (voices != null) {
                for (i in 0 until voices.length()) {
                    if (voices.optString(i) == slot) return i
                }
            }
            return if (slot == "M1") 1 else 0
        }

        /** Resolves voice profile parameters (speaker slot, speed scale, pitch shift & range). */
        fun resolveVoice(voice: String, config: JSONObject? = null): VoiceConfig {
            val canonical = canonicalVoice(voice, config)
            if (canonical == "M2") {
                return VoiceConfig(voiceIdx = speakerIndex("M1", config))
            }
            val profile = config?.optJSONObject("voice_profiles")?.optJSONObject(canonical)
            if (profile != null) {
                val slot = profile.optString("speaker_slot", canonical).ifEmpty { canonical }
                return VoiceConfig(
                    voiceIdx = speakerIndex(slot, config),
                    speedScale = profile.optDouble("speed", 1.0).toFloat(),
                    pitchShift = profile.optDouble("pitch_shift", 0.0).toFloat(),
                    pitchRange = profile.optDouble("pitch_range", 1.0).toFloat()
                )
            }
            return when (canonical) {
                "F1" -> VoiceConfig(voiceIdx = 0, pitchShift = -0.0265f)
                "M1" -> VoiceConfig(voiceIdx = 1, pitchShift = 0.0710f)
                "F2" -> VoiceConfig(voiceIdx = 0, speedScale = 0.985f, pitchShift = -0.3036f, pitchRange = 0.95f)
                "F3" -> VoiceConfig(voiceIdx = 0, speedScale = 1.03f, pitchShift = 0.1165f, pitchRange = 1.20f)
                else -> VoiceConfig(voiceIdx = 0, pitchShift = -0.0265f) // F1 standard female fallback
            }
        }
    }
}
