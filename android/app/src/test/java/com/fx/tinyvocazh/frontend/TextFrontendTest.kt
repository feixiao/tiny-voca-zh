package com.fx.tinyvocazh.frontend

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

/**
 * Equivalence tests: the Kotlin front end must produce exactly the same
 * (token ids, tone ids) and sentence splits as the web worker (worker.js),
 * against which [RefCorpus] was generated.
 */
class TextFrontendTest {

    private fun assetFile(name: String): File = File("src/main/assets", name)

    private fun symbolToId(): Map<String, Int> {
        val cfg = JSONObject(assetFile("config.json").readText())
        val symbols = cfg.getJSONArray("symbols")
        return (0 until symbols.length()).associate { symbols.getString(it) to it }
    }

    private fun dict(): Map<String, String> {
        val json = JSONObject(assetFile("pinyin_dict.json").readText())
        val m = HashMap<String, String>(json.length())
        val keys = json.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            m[k] = json.getString(k)
        }
        return m
    }

    @Test
    fun splitSentencesMatchesWebWorker() {
        for (ref in RefCorpus.texts) {
            assertEquals(
                "sentences for: ${ref.text}",
                ref.allSentences,
                TextFrontend.splitSentences(ref.text)
            )
        }
    }

    @Test
    fun splitSentencesPreservesDialogueQuotes() {
        val dialogue = "她说：“你好！”然后离开了。"
        val expected = listOf("她说：“你好！”", "然后离开了。")
        assertEquals(expected, TextFrontend.splitSentences(dialogue))
    }

    @Test
    fun phonemizeMatchesWebWorker() {
        val sym = symbolToId()
        val d = dict()
        for (ref in RefCorpus.texts) {
            for (s in ref.sentences) {
                val p = TextFrontend.phonemize(s.text, d, sym)
                assertArrayEquals("token ids for: ${s.text}", s.ids, p.ids)
                assertArrayEquals("tone ids for: ${s.text}", s.stress, p.stress)
            }
        }
    }

    @Test
    fun phonemizeIsDeterministicAndBounded() {
        val sym = symbolToId()
        val d = dict()
        val a = TextFrontend.phonemize("一个好人，看看妈妈。", d, sym)
        val b = TextFrontend.phonemize("一个好人，看看妈妈。", d, sym)
        assertArrayEquals(a.ids, b.ids)
        assertArrayEquals(a.stress, b.stress)
        assertEquals(sym.getValue("<bos>"), a.ids.first())
        assertEquals(sym.getValue("<eos>"), a.ids.last())
        a.stress.forEach { assertEquals("tone out of range: $it", true, it in 0..5) }
    }

    @Test
    fun normalizeNumbersBehavesLikeWebWorker() {
        // Spot checks of the text normalization stage (same regexes as worker.js).
        assertEquals("二零二六年", TextFrontend.normalizeNumbers("2026年"))
        assertEquals("十五点整", TextFrontend.normalizeNumbers("15:00"))
        assertEquals("十二点半", TextFrontend.normalizeNumbers("12:30"))
        assertEquals("一百二十元", TextFrontend.normalizeNumbers("¥120"))
        assertEquals("百分之八十", TextFrontend.normalizeNumbers("80%"))
        assertEquals("三点一四", TextFrontend.normalizeNumbers("3.14"))
        assertEquals("一三八零零一三八零零零", TextFrontend.normalizeNumbers("13800138000"))
        assertEquals("二百一十", TextFrontend.normalizeNumbers("210"))
    }
}
