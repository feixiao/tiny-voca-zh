"""Mandarin Chinese G2P (Grapheme-to-Phoneme) and Tone Sandhi for tiny-voca-zh.

Converts normalized Chinese text into a sequence of phonemes (initials and finals)
with tone features (1-4 for lexical tones, 5 for neutral tone, 0 for punctuation/special).
Handles 3-3 tone sandhi, '一' and '不' tone sandhi, and neutral tone reduction.
"""

import re
from typing import List, Tuple
import jieba
import pypinyin
from pypinyin import pinyin, Style

# Standard 23 Initials
INITIALS = (
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s", "y", "w"
)

# Standard 38 Finals
FINALS = (
    "a", "o", "e", "ê", "i", "u", "v",
    "ai", "ei", "ao", "ou",
    "ia", "ie", "iao", "iu",
    "ua", "uo", "uai", "ui",
    "ve", "io",
    "an", "en", "ang", "eng", "ong",
    "ian", "in", "iang", "ing", "iong",
    "uan", "un", "uang", "ueng",
    "van", "vn",
    "er", "ir", "iz"
)

# Sort initials by descending length for greedy matching
_SORTED_INITIALS = tuple(sorted(INITIALS, key=len, reverse=True))

# Neutral tone particles and suffixes
NEUTRAL_WORDS = {
    "的", "地", "得", "了", "着", "过", "吗", "呢", "吧", "啊", "呀", "哪", "么", "们", "子", "头", "啦", "嘛"
}


def split_pinyin(py_str: str) -> Tuple[str, str, int]:
    """Split a pinyin syllable (with tone number at end, e.g. 'hao3', 'ai4', 'lü4')
    into (initial, final, tone).
    Tone is 1-5 (5 is neutral).
    Returns (initial, final, tone).
    """
    py_str = py_str.lower().strip()
    if not py_str:
        return ("", "", 0)
        
    # Extract tone
    if py_str[-1].isdigit():
        tone = int(py_str[-1])
        syl = py_str[:-1]
    else:
        tone = 5
        syl = py_str
        
    if tone == 0:
        tone = 5  # normalize 0 -> 5 for neutral tone

    # Normalize spelling variations: ü -> v
    syl = syl.replace("ü", "v").replace("u:", "v")

    # Handle j, q, x, y + u... which are actually v (ü)...
    if syl.startswith(("j", "q", "x", "y")):
        prefix = syl[0]
        rest = syl[1:]
        if rest.startswith("u"):
            if rest == "u":
                rest = "v"
            elif rest == "ue":
                rest = "ve"
            elif rest == "uan":
                rest = "van"
            elif rest == "un":
                rest = "vn"
            syl = prefix + rest

    # Match initial
    initial = ""
    for init in _SORTED_INITIALS:
        if syl.startswith(init):
            initial = init
            final = syl[len(init):]
            break
    else:
        final = syl

    # Normalize final spelling
    if final == "ue":
        final = "ve"
    elif final == "uen":
        final = "un"
    elif final == "uei":
        final = "ui"
    elif final == "iou":
        final = "iu"

    # Apical vowels: zhi, chi, shi, ri -> ir; zi, ci, si -> iz
    if final == "i":
        if initial in ("zh", "ch", "sh", "r"):
            final = "ir"
        elif initial in ("z", "c", "s"):
            final = "iz"

    return initial, final, tone


def apply_tone_sandhi(words_pinyin: List[Tuple[str, str, int, str]]) -> List[Tuple[str, str, int, str]]:
    """Apply Chinese tone sandhi rules to a sequence of (char, initial, final, tone).

    1. '一' (yī):
       - Before tone 4: becomes tone 2 (yí)
       - Before tone 1, 2, 3: becomes tone 4 (yì)
       - In ordinals / digits / phrase-final: remains tone 1
    2. '不' (bù):
       - Before tone 4: becomes tone 2 (bú)
       - Otherwise: remains tone 4
    3. Consecutive tone 3 (3-3 sandhi):
       - If syllable N and N+1 both have tone 3, syllable N becomes tone 2!
    4. Reduplication neutral tone:
       - AA (e.g. 看看, 妈妈) -> second A becomes neutral tone (5)
    """
    n = len(words_pinyin)
    if n == 0:
        return words_pinyin

    result = [list(item) for item in words_pinyin]

    # Rule 1 & 2: '一' and '不' sandhi & reduplication
    for i in range(n):
        char, init, fin, tone = result[i]
        
        # Check next syllable's tone if next exists and is a Chinese character
        next_tone = result[i + 1][3] if (i + 1 < n and result[i + 1][3] > 0) else None
        prev_char = result[i - 1][0] if i > 0 else ""

        # Reduplication AA -> A A(neutral)
        if i + 1 < n and char == result[i + 1][0] and char not in "一二三四五六七八九十":
            result[i + 1][3] = 5

        # Particle neutral tone
        if char in NEUTRAL_WORDS:
            result[i][3] = 5

        # '不' sandhi
        if char == "不":
            next_char = result[i + 1][0] if i + 1 < n else ""
            # Reduplication verb/adj+不+verb/adj: 好不好, 是不是, 行不行, 去不去 -> neutral tone (5)
            if prev_char and next_char and prev_char == next_char and prev_char not in "一二三四五六七八九十零百千万亿":
                result[i][3] = 5
            elif next_tone == 4:
                result[i][3] = 2
            else:
                result[i][3] = 4
        # '一' sandhi
        if char == "一":
            next_char = result[i + 1][0] if i + 1 < n else ""
            # Reduplication verb+一+verb: 看一看, 走一走 -> neutral tone (5)
            if prev_char and next_char and prev_char == next_char and prev_char not in "一二三四五六七八九十零百千万亿":
                result[i][3] = 5
            # Ordinals: 第一, 周一, 初一, 一月, 一日 etc.
            elif prev_char in ("第", "周", "初", "礼拜"):
                result[i][3] = 1
            elif next_tone is not None:
                if next_tone == 4:
                    result[i][3] = 2
                elif next_tone in (1, 2, 3):
                    result[i][3] = 4
                else:
                    result[i][3] = 1
            else:
                result[i][3] = 1
    # Rule 3: 3-3 Tone Sandhi (two consecutive 3rd tones -> 2nd + 3rd tone)
    # Applied from right to left or left to right
    for i in range(n - 1):
        if result[i][3] == 3 and result[i + 1][3] == 3:
            result[i][3] = 2

    return [tuple(item) for item in result]


def g2p(text: str) -> List[Tuple[str, int]]:
    """Convert Chinese text into a list of (phoneme_token, tone_id).

    Punctuation marks get tone_id = 0.
    Initial and Final tokens get the corresponding syllable's tone_id (1-5).
    """
    # Segment text into words with jieba for polyphone accuracy
    words = jieba.lcut(text, cut_all=False)
    
    parsed = []
    for word in words:
        # Check if word is punctuation / spaces
        if re.fullmatch(r'[\s,\.\?!;:\"\'\(\)—…]+', word):
            for ch in word:
                if not ch.isspace():
                    parsed.append((ch, "", "", 0))
            continue

        # Get pinyin with tone numbers (style=TONE3, neutral_tone_with_five=True)
        py_list = pinyin(word, style=Style.TONE3, neutral_tone_with_five=True)
        for char, py_entry in zip(word, py_list):
            py_str = py_entry[0] if py_entry else ""
            if not py_str or not any(c.isalpha() for c in py_str):
                # Punctuation or non-alphabetic
                if char.strip():
                    parsed.append((char, "", "", 0))
            else:
                init, fin, tone = split_pinyin(py_str)
                parsed.append((char, init, fin, tone))

    # Apply tone sandhi
    sandhi_parsed = apply_tone_sandhi(parsed)

    # Convert to token sequence: (phoneme, tone)
    tokens = []
    for char, init, fin, tone in sandhi_parsed:
        if fin == "" and init == "":
            # Punctuation token
            tokens.append((char, 0))
        else:
            if init:
                tokens.append((init, tone))
            if fin:
                tokens.append((fin, tone))

    return tokens
