package com.fx.tinyvocazh.frontend

/**
 * Mandarin Chinese front end: text -> phoneme ids + tone ids.
 *
 * Ported 1:1 from the web client (`web/public/worker.js`) so the Android app
 * feeds the ONNX model exactly the same tokens the browser demo does:
 *
 *   text normalization (numbers/dates/times/currency/percent)
 *   -> per-character pinyin lookup (pinyin_dict.json)
 *   -> initial/final split (23 initials, 38 finals)
 *   -> tone sandhi (一/不 before 4th tone, 3-3 sandhi, reduplication, particles)
 *   -> symbol ids + tone (stress) ids
 */
object TextFrontend {

    data class Phonemized(val ids: IntArray, val stress: IntArray)

    /** 23 initials in matching order (two-letter before their one-letter prefix). */
    val initials = listOf(
        "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
        "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w"
    )

    private val digits = mapOf(
        '0' to "零", '1' to "一", '2' to "二", '3' to "三", '4' to "四",
        '5' to "五", '6' to "六", '7' to "七", '8' to "八", '9' to "九"
    )

    private val units = arrayOf("", "十", "百", "千")
    private val bigUnits = arrayOf("", "万", "亿")

    private const val punctChars = ",.?!;:\"'()—…"
    private const val neutralChars = "的地得了吗呢吧啊呀哪么们子头啦嘛"
    private const val digitsOrNums = "一二三四五六七八九十零百千万亿"
    private const val ordinalPrefixes = "第周初"
    // ------------------------------------------------------------------
    // Text normalization
    // ------------------------------------------------------------------

    fun normalizeDecimalOrInt(str: String): String {
        val s = str.trim()
        if (s.isEmpty()) return "零"
        if ("." in s) {
            val parts = s.split(".", limit = 2)
            var p1 = parts[0]
            val p2 = if (parts.size > 1) parts[1] else ""
            val isNeg = p1.startsWith("-")
            if (isNeg) p1 = p1.substring(1)
            val prefix = if (isNeg) "负" else ""
            val intPart = if (p1.isEmpty()) "零" else (p1.toLongOrNull()?.let { numToChinese(it) } ?: "零")
            val decPart = p2.map { digits[it] ?: it.toString() }.joinToString("")
            return prefix + intPart + (if (decPart.isNotEmpty()) "点" + decPart else "")
        }
        return s.toLongOrNull()?.let { numToChinese(it) } ?: s
    }

    fun normalizeNumbers(text: String): String {
        var t = text.replace(Regex("""(\d{2,4})年""")) { m ->
            m.groupValues[1].map { digits[it] ?: it.toString() }.joinToString("") + "年"
        }
        t = t.replace(Regex("""(?<!\d)(\d{1,2}):(\d{2})(?!\d)""")) { m ->
            val h = m.groupValues[1].toLong()
            val mi = m.groupValues[2].toLong()
            numToChinese(h) + "点" + when (mi) {
                0L -> "整"
                30L -> "半"
                else -> numToChinese(mi) + "分"
            }
        }
        t = t.replace(Regex("""(-?(?:\d+(\.\d+)?|\.\d+))\s*(?:℃|°[Cc])""")) { m ->
            val v = m.groupValues[1]
            if (v.startsWith("-")) {
                "零下" + normalizeDecimalOrInt(v.substring(1)) + "摄氏度"
            } else {
                normalizeDecimalOrInt(v) + "摄氏度"
            }
        }
        t = t.replace(Regex("""(-?)[¥￥](\d+(\.\d+)?|\.\d+)""")) { m ->
            val prefix = if (m.groupValues[1] == "-") "负" else ""
            prefix + normalizeDecimalOrInt(m.groupValues[2]) + "元"
        }
        t = t.replace(Regex("""(-?(?:\d+(\.\d+)?|\.\d+))%""")) { m ->
            val v = m.groupValues[1]
            if (v.startsWith("-")) {
                "负百分之" + normalizeDecimalOrInt(v.substring(1))
            } else {
                "百分之" + normalizeDecimalOrInt(v)
            }
        }
        t = t.replace(Regex("""(?<!\d)(\d+)/(\d+)(?!\d)""")) { m ->
            val n = m.groupValues[1].toLong()
            val d = m.groupValues[2].toLong()
            numToChinese(d) + "分之" + numToChinese(n)
        }
        t = t.replace(Regex("""(?<![a-zA-Z0-9])(-?)(\d+)?\.(\d+)(?!\d)""")) { m ->
            val prefix = if (m.groupValues[1] == "-") "负" else ""
            val intPart = if (m.groupValues[2].isNotEmpty()) {
                m.groupValues[2].toLongOrNull()?.let { numToChinese(it) } ?: "零"
            } else "零"
            val decPart = m.groupValues[3].map { digits[it] ?: it.toString() }.joinToString("")
            prefix + intPart + "点" + decPart
        }
        t = t.replace(Regex("""(?<!\d)\d{7,}(?!\d)""")) { m ->
            m.value.map { digits[it] ?: it.toString() }.joinToString("")
        }
        t = t.replace(Regex("""(?<![a-zA-Z0-9])-(0|[1-9]\d*)(?!\d)""")) { m ->
            "负" + (m.groupValues[1].toLongOrNull()?.let { numToChinese(it) } ?: m.groupValues[1])
        }
        t = t.replace(Regex("""(?<!\d)\d+(?!\d)""")) { m ->
            m.value.toLongOrNull()?.let { numToChinese(it) } ?: m.value
        }
        return t
    }

    fun numToChinese(n: Long): String {
        if (n == 0L) return "零"
        if (n < 0) return "负" + numToChinese(-n)
        var s = n.toString()
        val groups = ArrayList<String>()
        while (s.length > 0) {
            val from = maxOf(0, s.length - 4)
            groups.add(s.substring(from))
            s = s.substring(0, from)
        }
        var res = ""
        for (i in groups.indices) {
            val sec = numToChineseSection(groups[i])
            if (sec.isNotEmpty()) {
                res = sec + bigUnits[i] + res
            } else if (res.isNotEmpty() && !res.startsWith("零")) {
                res = "零" + res
            }
        }
        var r = res.replace(Regex("零+"), "零").replace(Regex("零+$"), "")
        if (r.startsWith("一十")) r = r.drop(1)
        return if (r.isEmpty()) "零" else r
    }

    private fun numToChineseSection(s: String): String {
        val v = s.toLong()
        if (v == 0L) return ""
        var res = ""
        var zeroFlag = false
        val p = s.padStart(4, '0')
        for (i in 0 until 4) {
            val d = p[i].digitToInt()
            val u = units[3 - i]
            if (d != 0) {
                if (zeroFlag) {
                    res += "零"
                    zeroFlag = false
                }
                res += (digits[p[i]] ?: p[i].toString()) + u
            } else if (res.isNotEmpty()) {
                zeroFlag = true
            }
        }
        return if (res.startsWith("一十")) res.drop(1) else res
    }

    fun normalizePunct(text: String): String {
        var t = text
        for ((k, v) in punctMap) t = t.replace(k, v)
        return t
    }

    private val punctMap = linkedMapOf(
        "：" to ":", "；" to ";", "，" to ",", "。" to ".", "！" to "!", "？" to "?",
        "“" to "\"", "”" to "\"", "‘" to "'", "’" to "'", "（" to "(", "）" to ")",
        "【" to "(", "】" to ")", "《" to "\"", "》" to "\"", "、" to ",",
        "—" to "—", "……" to "…", "～" to "—"
    )

    // ------------------------------------------------------------------
    // Pinyin -> initial / final / tone
    // ------------------------------------------------------------------

    /**
     * Splits a pinyin syllable with trailing tone digit (e.g. "hao3", "lü4")
     * into (initial, final, tone). Tone 5 is neutral; a missing digit is 5.
     */
    fun splitPinyin(input: String): Triple<String, String, Int> {
        var py = input.lowercase().trim()
        if (py.isEmpty()) return Triple("", "", 0)
        var tone = 5
        val last = py.last()
        if (last.isDigit()) {
            val d = last.digitToInt()
            tone = if (d == 0) 5 else d
            py = py.dropLast(1)
        }
        py = py.replace("ü", "v").replace("u:", "v")
        if (py.isNotEmpty() && py.first() in "jqxy") {
            val p = py[0]
            val rest = py.drop(1)
            py = p + when (rest) {
                "u" -> "v"
                "ue" -> "ve"
                "uan" -> "van"
                "un" -> "vn"
                else -> rest
            }
        }
        var init = ""
        for (i in initials) {
            if (py.startsWith(i)) {
                init = i
                py = py.drop(i.length)
                break
            }
        }
        var fin = py
        fin = when (fin) {
            "ue" -> "ve"
            "uen" -> "un"
            "uei" -> "ui"
            "iou" -> "iu"
            else -> fin
        }
        // Apical vowels: zhi/chi/shi/ri -> ir, zi/ci/si -> iz
        if (fin == "i") {
            fin = when {
                init in listOf("zh", "ch", "sh", "r") -> "ir"
                init in listOf("z", "c", "s") -> "iz"
                else -> fin
            }
        }
        return Triple(init, fin, tone)
    }

    // ------------------------------------------------------------------
    // Full pipeline
    // ------------------------------------------------------------------

    /**
     * Converts text to (token ids, tone ids) using [dict] (char -> pinyin)
     * and [symbolToId] (vocabulary). Mirrors worker.js `phonemize`.
     */
    fun phonemize(text: String, dict: Map<String, String>, symbolToId: Map<String, Int>): Phonemized {
        val t = normalizePunct(normalizeNumbers(text))
        val parsed = Array(t.length) { CharPhone() }
        for (i in t.indices) {
            val ch = t[i].toString()
            if (t[i].isWhitespace() || punctChars.contains(ch)) {
                if (!t[i].isWhitespace()) parsed[i] = CharPhone(ch = ch)
            } else {
                dict[ch]?.let { py ->
                    val (init, fin, tone) = splitPinyin(py)
                    parsed[i] = CharPhone(ch, init, fin, tone)
                }
            }
        }

        // Tone sandhi (same rules and order as worker.js).
        for (i in parsed.indices) {
            val cur = parsed[i]
            val next = parsed.getOrNull(i + 1)
            val nextTone = next?.tone ?: 0
            // Reduplication AA -> second is neutral.
            if (next != null && cur.ch == next.ch) parsed[i + 1].tone = 5
            // Particle neutral tone.
            if (neutralChars.contains(cur.ch)) parsed[i].tone = 5
            // 不 before 4th -> 2nd; verb+不+verb -> 5 (neutral).
            if (cur.ch == "不") {
                val prev = parsed.getOrNull(i - 1)
                val prevCh = prev?.ch ?: ""
                val nextCh = next?.ch ?: ""
                if (prevCh.isNotEmpty() && nextCh.isNotEmpty() && prevCh == nextCh && !digitsOrNums.contains(prevCh)) {
                    parsed[i].tone = 5
                } else if (nextTone == 4) {
                    parsed[i].tone = 2
                }
            }
            // 一 before 4th -> 2nd; before 1/2/3 -> 4th; verb+一+verb -> 5; ordinals -> 1.
            if (cur.ch == "一") {
                val prev = parsed.getOrNull(i - 1)
                val prevCh = prev?.ch ?: ""
                val nextCh = next?.ch ?: ""
                if (prevCh.isNotEmpty() && nextCh.isNotEmpty() && prevCh == nextCh && !digitsOrNums.contains(prevCh)) {
                    parsed[i].tone = 5
                } else if (prevCh.isNotEmpty() && (ordinalPrefixes.contains(prevCh) || prevCh == "礼拜")) {
                    parsed[i].tone = 1
                } else if (nextTone == 4) {
                    parsed[i].tone = 2
                } else if (nextTone in 1..3) {
                    parsed[i].tone = 4
                }
            }
        }
        // 3-3 consecutive sandhi, left to right.
        for (i in 0 until parsed.size - 1) {
            if (parsed[i].tone == 3 && parsed[i + 1].tone == 3) parsed[i].tone = 2
        }

        val ids = ArrayList<Int>(parsed.size + 2)
        val stress = ArrayList<Int>(parsed.size + 2)
        ids.add(symbolToId["<bos>"]?.takeIf { it != 0 } ?: 1)
        stress.add(0)
        for ((ch, init, fin, tone) in parsed) {
            val tn = tone.coerceIn(0, 5)
            if (init.isEmpty() && fin.isEmpty()) {
                if (symbolToId.containsKey(ch)) {
                    ids.add(symbolToId.getValue(ch))
                    stress.add(0)
                }
            } else {
                if (init.isNotEmpty() && symbolToId.containsKey(init)) {
                    ids.add(symbolToId.getValue(init))
                    stress.add(tn)
                }
                if (fin.isNotEmpty() && symbolToId.containsKey(fin)) {
                    ids.add(symbolToId.getValue(fin))
                    stress.add(tn)
                }
            }
        }
        ids.add(symbolToId["<eos>"]?.takeIf { it != 0 } ?: 2)
        stress.add(0)
        return Phonemized(ids.toIntArray(), stress.toIntArray())
    }

    /**
     * Splits text into sentences on 。！？!?；; and newlines, keeping the
     * terminating punctuation attached. Mirrors worker.js `splitSentences`.
     */
    fun splitSentences(text: String): List<String> {
        val re = Regex("[。！？!?；;\\n]+[”’'\"\\)）】》]*")
        val out = ArrayList<String>()
        var last = 0
        for (m in re.findAll(text)) {
            val s = text.substring(last, m.range.last + 1).trim()
            if (s.isNotEmpty()) out.add(s)
            last = m.range.last + 1
        }
        val tail = text.substring(last).trim()
        if (tail.isNotEmpty()) out.add(tail)
        return out
    }
}

private data class CharPhone(
    var ch: String = "",
    var init: String = "",
    var fin: String = "",
    var tone: Int = 0
)

