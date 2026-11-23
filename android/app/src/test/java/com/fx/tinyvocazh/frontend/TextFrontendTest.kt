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
    fun splitSentencesComplexPunctuationAndWhitespace() {
        // 1. Semicolon lists and multi-clause statements
        val semiText = "会议纪要：第一项顺利完成；第二项正在推进；第三项暂缓。"
        val expSemi = listOf("会议纪要：第一项顺利完成；", "第二项正在推进；", "第三项暂缓。")
        assertEquals(expSemi, TextFrontend.splitSentences(semiText))

        // 2. Multiple consecutive exclamations and questions
        val multiPunct = "天哪！！！真的吗？？？太不可思议了。"
        val expMulti = listOf("天哪！！！", "真的吗？？？", "太不可思议了。")
        assertEquals(expMulti, TextFrontend.splitSentences(multiPunct))

        // 3. Newline separation
        val multiline = "第一行文本。\n第二行文本！\n第三行文本？"
        val expLines = listOf("第一行文本。", "第二行文本！", "第三行文本？")
        assertEquals(expLines, TextFrontend.splitSentences(multiline))

        // 4. Quotation mark wrapping at end of clause
        val quotes = "《原则》中写道：“实事求是。”大家都很赞同。"
        val expQuotes = listOf("《原则》中写道：“实事求是。”", "大家都很赞同。")
        assertEquals(expQuotes, TextFrontend.splitSentences(quotes))

        // 5. Blank or whitespace-only returns empty list
        assertEquals(emptyList<String>(), TextFrontend.splitSentences("   \n\t  "))
        assertEquals(emptyList<String>(), TextFrontend.splitSentences(""))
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
        assertEquals("今天气温二十五摄氏度", TextFrontend.normalizeNumbers("今天气温25℃"))
        assertEquals("夜间最低零下五摄氏度", TextFrontend.normalizeNumbers("夜间最低-5°C"))
        assertEquals("极寒零下三十八点五摄氏度", TextFrontend.normalizeNumbers("极寒-38.5℃"))
        assertEquals("亏损负五十元", TextFrontend.normalizeNumbers("亏损-¥50"))
        assertEquals("微额零点五元", TextFrontend.normalizeNumbers("微额¥.5"))
        assertEquals("回撤负百分之二十", TextFrontend.normalizeNumbers("回撤-20%"))
        assertEquals("小幅增长百分之零点五", TextFrontend.normalizeNumbers("小幅增长.5%"))
        assertEquals("下调负百分之零点五", TextFrontend.normalizeNumbers("下调-.5%"))
        assertEquals("浮点数零点五", TextFrontend.normalizeNumbers("浮点数.5"))
        assertEquals("负小数负零点二五", TextFrontend.normalizeNumbers("负小数-0.25"))
        assertEquals("温度负五度", TextFrontend.normalizeNumbers("温度-5度"))
        assertEquals("差值五-三", TextFrontend.normalizeNumbers("差值5-3"))
    }

    @Test
    fun splitPinyinRulesAndApicalVowels() {
        // 1. Standard initial and final split
        assertEquals(Triple("h", "ao", 3), TextFrontend.splitPinyin("hao3"))
        assertEquals(Triple("m", "a", 1), TextFrontend.splitPinyin("ma1"))

        // 2. Apical vowels: zhi/chi/shi/ri -> ir; zi/ci/si -> iz
        assertEquals(Triple("zh", "ir", 1), TextFrontend.splitPinyin("zhi1"))
        assertEquals(Triple("ch", "ir", 2), TextFrontend.splitPinyin("chi2"))
        assertEquals(Triple("sh", "ir", 4), TextFrontend.splitPinyin("shi4"))
        assertEquals(Triple("r", "ir", 4), TextFrontend.splitPinyin("ri4"))
        assertEquals(Triple("z", "iz", 1), TextFrontend.splitPinyin("zi1"))
        assertEquals(Triple("c", "iz", 2), TextFrontend.splitPinyin("ci2"))
        assertEquals(Triple("s", "iz", 4), TextFrontend.splitPinyin("si4"))

        // 3. Umlaut ü/u conversions (lü, ju, qu, xu)
        assertEquals(Triple("l", "v", 4), TextFrontend.splitPinyin("lü4"))
        assertEquals(Triple("j", "v", 1), TextFrontend.splitPinyin("ju1"))
        assertEquals(Triple("x", "ve", 2), TextFrontend.splitPinyin("xue2"))
        assertEquals(Triple("q", "van", 1), TextFrontend.splitPinyin("quan1"))
        assertEquals(Triple("x", "vn", 2), TextFrontend.splitPinyin("xun2"))

        // 4. Compound finals and default neutral tone
        assertEquals(Triple("l", "iu", 4), TextFrontend.splitPinyin("liu4"))
        assertEquals(Triple("g", "ui", 3), TextFrontend.splitPinyin("gui3"))
        assertEquals(Triple("d", "e", 5), TextFrontend.splitPinyin("de"))
        assertEquals(Triple("", "", 0), TextFrontend.splitPinyin(""))
    }

    @Test
    fun normalizePunctuationAndExtendedNumbers() {
        val rawPunct = "“你好，世界！这是：‘测试’（语音）……～”"
        val normPunct = TextFrontend.normalizePunct(rawPunct)
        assertEquals("\"你好,世界!这是:'测试'(语音)…—\"", normPunct)

        assertEquals("零", TextFrontend.numToChinese(0L))
        assertEquals("一亿", TextFrontend.numToChinese(100_000_000L))
        assertEquals("一万一", TextFrontend.numToChinese(10_001L))
        assertEquals("二千零二十六", TextFrontend.numToChinese(2026L))
        assertEquals("负十五", TextFrontend.numToChinese(-15L))
    }

    @Test
    fun toneSandhiRulesInPhonemize() {
        val sym = symbolToId()
        val d = dict()

        // 1. "不是" (不 before 4th tone -> tone 2) vs "不想" (不 before 3rd tone -> tone 4)
        val pBuShi = TextFrontend.phonemize("不是", d, sym)
        val pBuXiang = TextFrontend.phonemize("不想", d, sym)
        assertArrayEquals(intArrayOf(0, 2, 2, 4, 4, 0), pBuShi.stress)
        assertArrayEquals(intArrayOf(0, 4, 4, 3, 3, 0), pBuXiang.stress)

        // 2. "一个" (一 before 4th tone -> tone 2) vs "一天" (一 before 1st tone -> tone 4)
        val pYiGe = TextFrontend.phonemize("一个", d, sym)
        val pYiTian = TextFrontend.phonemize("一天", d, sym)
        assertArrayEquals(intArrayOf(0, 2, 2, 4, 4, 0), pYiGe.stress)
        assertArrayEquals(intArrayOf(0, 4, 4, 1, 1, 0), pYiTian.stress)

        // 3. "你好" (3-3 tone sandhi -> first syllable becomes tone 2)
        val pNiHao = TextFrontend.phonemize("你好", d, sym)
        assertArrayEquals(intArrayOf(0, 2, 2, 3, 3, 0), pNiHao.stress)

        // 4. "看看" (AA reduplication -> second syllable becomes neutral tone 5)
        val pKanKan = TextFrontend.phonemize("看看", d, sym)
        assertArrayEquals(intArrayOf(0, 4, 4, 5, 5, 0), pKanKan.stress)

        // 5. "第一天" (一 in ordinals keeps tone 1 even before tone 1)
        val pDiYiTian = TextFrontend.phonemize("第一天", d, sym)
        assertArrayEquals(intArrayOf(0, 4, 4, 1, 1, 1, 1, 0), pDiYiTian.stress)

        // 6. "看一看" (A-一-A reduplication verb -> 一 becomes neutral tone 5)
        val pKanYiKan = TextFrontend.phonemize("看一看", d, sym)
        assertArrayEquals(intArrayOf(0, 4, 4, 5, 5, 4, 4, 0), pKanYiKan.stress)

        // 7. A-不-A (好不好, 是不是 -> 不 becomes neutral tone 5)
        val pHaoBuHao = TextFrontend.phonemize("好不好", d, sym)
        val pShiBuShi = TextFrontend.phonemize("是不是", d, sym)
        assertArrayEquals(intArrayOf(0, 3, 3, 5, 5, 3, 3, 0), pHaoBuHao.stress)
        assertArrayEquals(intArrayOf(0, 4, 4, 5, 5, 4, 4, 0), pShiBuShi.stress)

        // 8. Modal particles (好啦, 就是嘛 -> neutral tone 5)
        val pHaoLa = TextFrontend.phonemize("好啦", d, sym)
        val pJiuShiMa = TextFrontend.phonemize("就是嘛", d, sym)
        assertArrayEquals(intArrayOf(0, 3, 3, 5, 5, 0), pHaoLa.stress)
        assertArrayEquals(intArrayOf(0, 4, 4, 4, 4, 5, 5, 0), pJiuShiMa.stress)
    }
    @Test
    fun phonemizeTokenLengthsAndNumberNormalizationEdgeCases() {
        val sym = symbolToId()
        val d = dict()

        // 1. Invariant: ids and stress arrays have identical length and bracketed by bos/eos
        val sampleTexts = listOf("你好！", "15:45", "80%", "￥50", "三点一四")
        for (st in sampleTexts) {
            val p = TextFrontend.phonemize(st, d, sym)
            assertEquals("ids and stress must have matching size for '$st'", p.ids.size, p.stress.size)
            assertEquals("Must start with bos (1)", 1, p.ids.first())
            assertEquals("Must end with eos (2)", 2, p.ids.last())
            assertEquals("Bos stress must be 0", 0, p.stress.first())
            assertEquals("Eos stress must be 0", 0, p.stress.last())
        }

        // 2. Empty text produces minimal bos/eos pair
        val pEmpty = TextFrontend.phonemize("", d, sym)
        assertEquals(2, pEmpty.ids.size)
        assertEquals(1, pEmpty.ids[0])
        assertEquals(2, pEmpty.ids[1])
        assertArrayEquals(intArrayOf(0, 0), pEmpty.stress)

        // 3. Extended number normalization cases
        assertEquals("五十元", TextFrontend.normalizeNumbers("￥50"))
        assertEquals("九点四十五分", TextFrontend.normalizeNumbers("9:45"))
        assertEquals("二十五点五", TextFrontend.normalizeNumbers("25.5"))
        assertEquals("零点零零一", TextFrontend.normalizeNumbers("0.001"))
        assertEquals("十", TextFrontend.numToChinese(10L))
        assertEquals("十四", TextFrontend.numToChinese(14L))
        assertEquals("一百一十", TextFrontend.numToChinese(110L))

        // 4. Large number section representation and zero-padding
        assertEquals("零", TextFrontend.numToChinese(0L))
        assertEquals("一百", TextFrontend.numToChinese(100L))
        assertEquals("一百零五", TextFrontend.numToChinese(105L))
        assertEquals("一千零五", TextFrontend.numToChinese(1005L))
        assertEquals("一亿", TextFrontend.numToChinese(100000000L))

        // 5. normalizePunct conversion for book titles, brackets, and caesura
        assertEquals("\"红楼梦\"", TextFrontend.normalizePunct("《红楼梦》"))
        assertEquals("(重要通知)", TextFrontend.normalizePunct("【重要通知】"))
        assertEquals("春,夏,秋,冬", TextFrontend.normalizePunct("春、夏、秋、冬"))
    }
}
