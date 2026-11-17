package com.fx.tinyvocazh.engine

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import kotlin.concurrent.thread

/**
 * Abstraction over audio playback output (AudioTrack on Android, mock in tests).
 */
interface AudioSink {
    fun play()
    fun pause()
    fun flush()
    fun stop()
    fun release()
    fun write(buffer: FloatArray, offset: Int, size: Int): Int
    val playbackHeadPosition: Long
}

class AndroidAudioTrackSink(sampleRate: Int) : AudioSink {
    private val track: AudioTrack

    init {
        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT
        )
        track = AudioTrack(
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
    }

    override fun play() {
        try {
            if (track.state == AudioTrack.STATE_INITIALIZED && track.playState != AudioTrack.PLAYSTATE_PLAYING) {
                track.play()
            }
        } catch (_: Throwable) {}
    }

    override fun pause() {
        try {
            if (track.state == AudioTrack.STATE_INITIALIZED) {
                track.pause()
            }
        } catch (_: Throwable) {}
    }

    override fun flush() {
        try {
            if (track.state == AudioTrack.STATE_INITIALIZED) {
                track.flush()
            }
        } catch (_: Throwable) {}
    }

    override fun stop() {
        try {
            if (track.state == AudioTrack.STATE_INITIALIZED && track.playState != AudioTrack.PLAYSTATE_STOPPED) {
                track.stop()
            }
        } catch (_: Throwable) {}
    }

    override fun release() {
        try {
            track.release()
        } catch (_: Throwable) {}
    }

    override fun write(buffer: FloatArray, offset: Int, size: Int): Int {
        return try {
            track.write(buffer, offset, size, AudioTrack.WRITE_BLOCKING)
        } catch (_: Throwable) {
            -1
        }
    }

    override val playbackHeadPosition: Long
        get() = try {
            track.playbackHeadPosition.toLong()
        } catch (_: Throwable) {
            0L
        }
}

/**
 * Streaming playback, mirroring the web livePlayer: sentences are queued as
 * they are synthesized and each one starts as soon as the previous ends,
 * keeping at least a 50 ms lead between sentences.
 */
class AudioPlayer(
    private val sampleRate: Int,
    private val sinkFactory: (Int) -> AudioSink = { rate -> AndroidAudioTrackSink(rate) },
    private val onStateChange: () -> Unit = {}
) {
    @Volatile private var muted = false
    @Volatile private var open = false
    @Volatile private var writerAlive = false

    private val queue = ArrayDeque<FloatArray>()
    private val queueLock = Any()

    @Volatile private var activeSink: AudioSink? = null
    @Volatile private var writerThread: Thread? = null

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
            if (!muted) {
                queue.addLast(samples)
            }
        }
    }

    /** All sentences have been queued (web `end`). */
    fun end() {
        open = false
        onStateChange()
    }

    /** Mutes, silences and flushes everything immediately (web `stop`). */
    fun stop() {
        muted = true
        open = false
        synchronized(queueLock) {
            queue.clear()
        }
        val sink = activeSink
        if (sink != null) {
            try { sink.pause() } catch (_: Throwable) {}
            try { sink.flush() } catch (_: Throwable) {}
            try { sink.stop() } catch (_: Throwable) {}
            try { sink.release() } catch (_: Throwable) {}
            activeSink = null
        }
        val thread = writerThread
        if (thread != null && thread != Thread.currentThread()) {
            thread.interrupt()
            try {
                thread.join(100)
            } catch (_: InterruptedException) {}
            writerThread = null
        }
        writerAlive = false
        onStateChange()
    }

    private fun writeInChunks(sink: AudioSink, buffer: FloatArray): Boolean {
        var offset = 0
        while (offset < buffer.size && !muted) {
            val toWrite = minOf(CHUNK_SIZE, buffer.size - offset)
            val written = sink.write(buffer, offset, toWrite)
            if (written <= 0 || muted) return false
            offset += written
        }
        return !muted
    }

    private fun startWriter() {
        val sink = sinkFactory(sampleRate)
        activeSink = sink
        sink.play()
        writerAlive = true
        val t = thread(name = "tiny-voca-zh-audio") {
            var hadSentence = false
            var writtenFrames = 0L
            try {
                while (!muted) {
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
                    if (hadSentence && !muted) {
                        val played = sink.playbackHeadPosition
                        val remaining = (writtenFrames - played).coerceAtLeast(0).toFloat() / sampleRate
                        val lead = (LEAD_SECONDS - remaining).coerceAtLeast(0f)
                        val n = (lead * sampleRate).toInt()
                        if (n > 0) {
                            val silence = FloatArray(n)
                            if (!writeInChunks(sink, silence)) break
                            writtenFrames += n
                        }
                    }
                    if (!writeInChunks(sink, s)) break
                    writtenFrames += s.size
                    hadSentence = true
                }
                while (!muted && sink.playbackHeadPosition < writtenFrames) {
                    try {
                        Thread.sleep(10)
                    } catch (_: InterruptedException) {
                        break
                    }
                }
            } finally {
                if (activeSink === sink) {
                    try { sink.stop() } catch (_: Throwable) {}
                    try { sink.release() } catch (_: Throwable) {}
                    activeSink = null
                }
                writerAlive = false
                onStateChange()
            }
        }
        writerThread = t
    }

    private companion object {
        const val LEAD_SECONDS = 0.05f
        const val CHUNK_SIZE = 2048
    }
}
