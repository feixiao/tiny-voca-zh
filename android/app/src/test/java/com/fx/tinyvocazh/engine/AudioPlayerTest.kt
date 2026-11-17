package com.fx.tinyvocazh.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CopyOnWriteArrayList

class AudioPlayerTest {

    class MockAudioSink : AudioSink {
        val events = CopyOnWriteArrayList<String>()
        val writtenSamples = CopyOnWriteArrayList<Float>()
        @Volatile var isPlaying = false
        @Volatile var isReleased = false
        @Volatile var currentHeadPosition: Long = 0

        override fun play() {
            events.add("play")
            isPlaying = true
        }

        override fun pause() {
            events.add("pause")
            isPlaying = false
        }

        override fun flush() {
            events.add("flush")
        }

        override fun stop() {
            events.add("stop")
            isPlaying = false
        }

        override fun release() {
            events.add("release")
            isReleased = true
        }

        override fun write(buffer: FloatArray, offset: Int, size: Int): Int {
            if (isReleased) return -1
            events.add("write:$size")
            for (i in offset until offset + size) {
                writtenSamples.add(buffer[i])
            }
            currentHeadPosition += size
            return size
        }

        override val playbackHeadPosition: Long
            get() = currentHeadPosition
    }

    @Test
    fun stopSilencesAndReleasesActiveSink() {
        val sinks = mutableListOf<MockAudioSink>()
        val player = AudioPlayer(
            sampleRate = 24000,
            sinkFactory = {
                val s = MockAudioSink()
                sinks.add(s)
                s
            }
        )

        player.begin()
        player.add(FloatArray(4800) { 1.0f })
        Thread.sleep(50)
        player.stop()

        assertFalse("Player must report not playing after stop()", player.isPlaying)
        assertEquals(1, sinks.size)
        val sink = sinks[0]
        assertTrue("Sink must have received pause", sink.events.contains("pause"))
        assertTrue("Sink must have received flush", sink.events.contains("flush"))
        assertTrue("Sink must have received release", sink.isReleased)
    }

    @Test
    fun beginStopsAndReleasesPreviousSinkBeforeStartingNew() {
        val sinks = mutableListOf<MockAudioSink>()
        val player = AudioPlayer(
            sampleRate = 24000,
            sinkFactory = {
                val s = MockAudioSink()
                sinks.add(s)
                s
            }
        )

        player.begin()
        player.add(FloatArray(2400) { 1.0f })
        Thread.sleep(50)

        // Switch to new playback (e.g. user switched character or started new speech)
        player.begin()
        player.add(FloatArray(1200) { 2.0f })
        player.end()

        assertEquals("Must create two sinks", 2, sinks.size)
        assertTrue("First sink must be released", sinks[0].isReleased)
        assertTrue("First sink must have been paused/flushed", sinks[0].events.contains("flush"))

        Thread.sleep(100)
        player.stop()
        assertTrue("Second sink must be released", sinks[1].isReleased)

        // All samples on the second sink must only be 2.0f (never 1.0f from previous character)
        assertTrue("Second sink must contain samples", sinks[1].writtenSamples.isNotEmpty())
        for (sample in sinks[1].writtenSamples) {
            assertEquals(2.0f, sample, 0.001f)
        }
    }

    @Test
    fun queueIsFlushedOnStop() {
        val sinks = mutableListOf<MockAudioSink>()
        val player = AudioPlayer(
            sampleRate = 24000,
            sinkFactory = {
                val s = MockAudioSink()
                sinks.add(s)
                s
            }
        )

        player.begin()
        player.add(FloatArray(2000) { 1.0f })
        player.add(FloatArray(2000) { 1.0f })
        player.add(FloatArray(2000) { 1.0f })
        // Immediately stop before all sentences are consumed
        player.stop()

        assertFalse(player.isPlaying)
        assertTrue(sinks[0].isReleased)
    }
}
