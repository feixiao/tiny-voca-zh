"""Chinese Text Normalization (TN) for tiny-voca-zh.

Converts digits, dates, percentages, currency, time, and punctuation into
spoken Chinese characters.
"""

import re
import zhconv

DIGITS = {
    "0": "零", "1": "一", "2": "二", "3": "三", "4": "四",
    "5": "五", "6": "六", "7": "七", "8": "八", "9": "九"
}

UNITS = ["", "十", "百", "千"]
BIG_UNITS = ["", "万", "亿", "兆"]

# Full-width to half-width / standard punctuation mapping
PUNCT_MAP = {
    "：": ":", "；": ";", "，": ",", "。": ".", "！": "!", "？": "?",
    "“": '"', "”": '"', "‘": "'", "’": "'", "（": "(", "）": ")",
    "【": "(", "】": ")", "《": '"', "》": '"', "、": ",", "—": "—",
    "……": "…", "…": "…", "～": "—", "—": "—", "-": "—"
}


def num_to_chinese_section(num_str: str) -> str:
    """Convert an integer string up to 4 digits (0-9999) to Chinese."""
    val = int(num_str)
    if val == 0:
        return ""
    
    s = ""
    num_str = num_str.zfill(4)
    zero_flag = False
    
    for i, char in enumerate(num_str):
        d = int(char)
        unit = UNITS[3 - i]
        if d != 0:
            if zero_flag:
                s += "零"
                zero_flag = False
            s += DIGITS[char] + unit
        else:
            if s:  # only set zero_flag if there are already leading non-zero digits
                zero_flag = True
                
    # Special case: 10-19 starts with "一十", standard oral Chinese prefers "十"
    if s.startswith("一十"):
        s = s[1:]
    return s


def num_to_chinese_int(num: int) -> str:
    """Convert any non-negative integer to Chinese oral representation."""
    if num == 0:
        return "零"
    if num < 0:
        return "负" + num_to_chinese_int(-num)
        
    s_val = str(num)
    length = len(s_val)
    parts = []
    
    # Split into 4-digit groups from right to left
    groups = []
    while s_val:
        groups.append(s_val[-4:])
        s_val = s_val[:-4]
        
    result = ""
    for idx, grp in enumerate(groups):
        sec_str = num_to_chinese_section(grp)
        if sec_str:
            sec_str += BIG_UNITS[idx]
            result = sec_str + result
        elif result and not result.startswith("零"):
            result = "零" + result
            
    # Clean up duplicate zeros
    result = re.sub("零+", "零", result)
    result = result.rstrip("零")
    if result.startswith("一十"):
        result = result[1:]
    return result or "零"


def digits_to_chinese(digit_str: str) -> str:
    """Read digits one by one (e.g. for phone numbers, years, codes)."""
    return "".join(DIGITS.get(ch, ch) for ch in digit_str)


def normalize_numbers(text: str) -> str:
    """Normalize numeric expressions in text to Chinese characters."""
    # 1. Year: 2026年 -> 二零二六年
    text = re.sub(r'(\d{2,4})年', lambda m: digits_to_chinese(m.group(1)) + "年", text)

    # 2. Time: 12:30 -> 十二点半, 12:00 -> 十二点整
    def replace_time(m):
        h, mn = int(m.group(1)), int(m.group(2))
        h_str = num_to_chinese_int(h)
        if mn == 0:
            return f"{h_str}点整"
        elif mn == 30:
            return f"{h_str}点半"
        else:
            return f"{h_str}点{num_to_chinese_int(mn)}分"
    text = re.sub(r'(?<!\d)(\d{1,2}):(\d{2})(?!\d)', replace_time, text)

    # 3. Temperature: 25℃ / -5℃ / 36.5°C
    def replace_temp(m):
        val = m.group(1)
        if val.startswith("-"):
            return "零下" + normalize_decimal_or_int(val[1:]) + "摄氏度"
        return normalize_decimal_or_int(val) + "摄氏度"
    text = re.sub(r'(-?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:℃|°[Cc])', replace_temp, text)

    # 4. Currency: ¥100 / $50 / -¥20 / ¥.5
    def replace_cny(m):
        prefix = "负" if m.group(1) == "-" else ""
        return prefix + normalize_decimal_or_int(m.group(2)) + "元"
    text = re.sub(r'(-?)[¥￥](\d+(?:\.\d+)?|\.\d+)', replace_cny, text)

    def replace_usd(m):
        prefix = "负" if m.group(1) == "-" else ""
        return prefix + normalize_decimal_or_int(m.group(2)) + "美元"
    text = re.sub(r'(-?)\$(\d+(?:\.\d+)?|\.\d+)', replace_usd, text)

    # 5. Percentage: 25.5% -> 百分之二十五点五, -20% -> 负百分之二十, .5% -> 百分之零点五
    def replace_percent(m):
        val = m.group(1)
        if val.startswith("-"):
            return "负百分之" + normalize_decimal_or_int(val[1:])
        return "百分之" + normalize_decimal_or_int(val)
    text = re.sub(r'(-?(?:\d+(?:\.\d+)?|\.\d+))%', replace_percent, text)

    # 6. Fractions: 1/2 -> 二分之一
    text = re.sub(r'(?<!\d)(\d+)/(\d+)(?!\d)', lambda m: f"{num_to_chinese_int(int(m.group(2)))}分之{num_to_chinese_int(int(m.group(1)))}", text)

    # 7. Decimals: 3.14 -> 三点一四, -3.14 -> 负三点一四, .5 -> 零点五
    def replace_decimal(m):
        sign = "负" if m.group(1) == "-" else ""
        int_part = num_to_chinese_int(int(m.group(2))) if m.group(2) else "零"
        dec_part = digits_to_chinese(m.group(3))
        return f"{sign}{int_part}点{dec_part}"
    text = re.sub(r'(?<![a-zA-Z0-9])(-?)(\d+)?\.(\d+)(?!\d)', replace_decimal, text)

    # 8. Phone / ID / long number strings (>= 7 digits): read one by one
    text = re.sub(r'(?<!\d)\d{7,}(?!\d)', lambda m: digits_to_chinese(m.group(0)), text)

    # 9. Negative integers: -5 -> 负五
    text = re.sub(r'(?<![a-zA-Z0-9])-(0|[1-9]\d*)(?!\d)', lambda m: "负" + num_to_chinese_int(int(m.group(1))), text)

    # 10. Remaining integers: 123 -> 一百二十三
    text = re.sub(r'(?<!\d)\d+(?!\d)', lambda m: num_to_chinese_int(int(m.group(0))), text)

    return text

def normalize_decimal_or_int(num_str: str) -> str:
    num_str = num_str.strip()
    if not num_str:
        return "零"
    if "." in num_str:
        p1, p2 = num_str.split(".", 1)
        is_neg = p1.startswith("-")
        if is_neg:
            p1 = p1[1:]
        prefix = "负" if is_neg else ""
        int_val = "零" if not p1 else num_to_chinese_int(int(p1))
        dec_part = digits_to_chinese(p2)
        return f"{prefix}{int_val}点{dec_part}" if dec_part else f"{prefix}{int_val}"
    return num_to_chinese_int(int(num_str))


def normalize_punctuation(text: str) -> str:
    """Normalize full-width punctuation and spaces."""
    for k, v in PUNCT_MAP.items():
        text = text.replace(k, v)
    # Collapse multiple punctuation
    text = re.sub(r'[,，]+', ',', text)
    text = re.sub(r'[!！]+', '!', text)
    text = re.sub(r'[?？]+', '?', text)
    text = re.sub(r'[\.。]+', '.', text)
    # Remove unsupported special symbols
    text = re.sub(r'[^\w\s,\.\?!;:\"\'\(\)—…]', '', text)
    return text


def normalize_text(text: str) -> str:
    """Full text normalization pipeline for Chinese TTS (standard Simplified Chinese)."""
    if not text:
        return ""
    text = zhconv.convert(text, "zh-cn")
    text = normalize_numbers(text)
    text = normalize_punctuation(text)
    return text
