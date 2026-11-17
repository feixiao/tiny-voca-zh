package com.fx.tinyvocazh.engine

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import kotlin.concurrent.thread

/**
 * Streaming playback, mirroring the web livePlayer: sentences are queued as
 * they are synthesized and each one starts as soon as the previous ends,
 * keeping at least a 50 ms lead between sentences.
 */
class AudioPlayer(
    private val sampleRate: Int,
    private val onStateChange: () -> Unit = {}
) {
    @Volatile private var muted = false
    @Volatile private var open = false
    @Volatile private var writerAlive = false

    private val queue = ArrayDeque<FloatArray>()
    private val queueLock = Any()

    val isPlaying: Boolean
        get() = !muted && (open || writerAlive)

    /** Restarts playback from a clean slate (web `begin`). */
    fun begin() {
        stop()
        open = true
        muted = false
        startWriter()
        onStateChange()
    }

    /** Queues a synthesized sentence (web `add`). Safe from any thread. */
    fun add(samples: FloatArray) {
        if (muted || samples.isEmpty()) return
        synchronized(queueLock) {
            queue.addLast(samples)
        }
    }

    /** All sentences have been queued (web `end`). */
    fun end() {
        open = false
        onStateChange()
    }

    /** Mutes and flushes everything (web `stop`). */
    fun stop() {
        muted = true
        open = false
        synchronized(queueLock) {
            queue.clear()
        }
        // Let the current writer drain out before a new one starts.
        var waited = 0
        while (writerAlive && waited < 500) {
            try {
                Thread.sleep(5)
            } catch (_: InterruptedException) {
                break
            }
            waited += 5
        }
        onStateChange()
    }

    private fun startWriter() {
        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT
        )
        val track = AudioTrack(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build(),
            AudioFormat.Builder()
                .setSampleRate(sampleRate)
                .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .build(),
            maxOf(minBuf, sampleRate / 2),
            AudioTrack.MODE_STREAM,
            0
        )
        track.play()
        writerAlive = true
        thread(name = "tiny-voca-zh-audio") {
            var hadSentence = false
            var writtenFrames = 0L
            while (true) {
                val s = synchronized(queueLock) {
                    if (queue.isNotEmpty()) queue.removeAt(0) else null
                }
                if (s == null) {
                    if (!open) break
                    try {
                        Thread.sleep(5)
                    } catch (_: InterruptedException) {
                        break
                    }
                    continue
                }
                if (hadSentence) {
                    val played = track.playbackHeadPosition.toLong()
                    val remaining = (writtenFrames - played).coerceAtLeast(0).toFloat() / sampleRate
                    val lead = (LEAD_SECONDS - remaining).coerceAtLeast(0f)
                    val n = (lead * sampleRate).toInt()
                    if (n > 0) {
                        track.write(FloatArray(n), 0, n, AudioTrack.WRITE_BLOCKING)
                        writtenFrames += n
                    }
                }
                track.write(s, 0, s.size, AudioTrack.WRITE_BLOCKING)
                writtenFrames += s.size
                hadSentence = true
            }
            writerAlive = false
            onStateChange()
        }
    }

    private companion object {
        const val LEAD_SECONDS = 0.05f
    }
}
