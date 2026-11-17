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
        pitchRange: Float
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
                audio
            } finally {
                results.close()
            }
        } finally {
            tensors.values.forEach { it.close() }
        }
    }

    /** Maps a voice name like the web worker: F1/F2 -> 0, M1/M2 -> 1. */
    fun voiceIndex(voice: String): Int {
        return when (voice.uppercase()) {
            "M1", "MALE", "M", "M2" -> 1
            else -> 0
        }
    }

    override fun close() {
        session.close()
        env.close()
    }
}
