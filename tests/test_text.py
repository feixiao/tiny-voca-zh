import pytest
from tiny_voca_zh.text import (
    phonemize, SYMBOLS, SYMBOL_TO_ID, NothingToPronounce, BOS, EOS,
    frontend_identity, frontend_fingerprint, FRONTEND_VERSION
)
from tiny_voca_zh.tn import normalize_text, normalize_numbers, normalize_punctuation, num_to_chinese_int
from tiny_voca_zh.g2p import g2p, split_pinyin, apply_tone_sandhi


def test_symbols_inventory():
    assert len(SYMBOLS) == 80
    assert len(set(SYMBOLS)) == 80  # Strict uniqueness
    assert all(SYMBOL_TO_ID[s] == idx for idx, s in enumerate(SYMBOLS))  # Bijective mapping

    # 1. Special tokens block (indices 0..4)
    assert list(SYMBOLS[:5]) == ["<pad>", "<bos>", "<eos>", "<sp>", "<unk>"]

    # 2. Punctuation block (indices 5..16)
    assert list(SYMBOLS[5:17]) == [",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…"]

    # 3. Phoneme inventory block (indices 17..79, 63 phonemes)
    assert len(SYMBOLS[17:]) == 63
    assert "zh" in SYMBOL_TO_ID
    assert "j" in SYMBOL_TO_ID
    assert "v" in SYMBOL_TO_ID
    assert "ir" in SYMBOL_TO_ID
    assert "iz" in SYMBOL_TO_ID
    assert "er" in SYMBOL_TO_ID

    from tiny_voca_zh.text import (
        SPECIALS, PUNCTUATION, INITIALS, FINALS,
        PHONE_IDS, VOWEL_IDS, CONSONANT_IDS
    )
    assert len(SPECIALS) == 5
    assert len(PUNCTUATION) == 12
    assert len(INITIALS) == 23
    assert len(FINALS) == 40
    assert len(PHONE_IDS) == 63
    assert len(VOWEL_IDS) == 40
    assert len(CONSONANT_IDS) == 23
    assert VOWEL_IDS.isdisjoint(CONSONANT_IDS)
    assert (VOWEL_IDS | CONSONANT_IDS) == PHONE_IDS

def test_frontend_fingerprint_and_identity():
    ident = frontend_identity()
    assert ident["language"] == "zh"
    assert ident["frontend_version"] == FRONTEND_VERSION
    assert ident["vocab_size"] == 80
    assert ident["num_tones"] == 6
    assert len(ident["symbols"]) == 80

    fp = frontend_fingerprint()
    assert isinstance(fp, str) and len(fp) == 64
    assert fp == frontend_fingerprint()  # Deterministic

def test_text_normalization():
    # Number conversion
    assert normalize_numbers("今年是2026年") == "今年是二零二六年"
    assert normalize_numbers("我有100元") == "我有一百元"
    assert normalize_numbers("完成了80%") == "完成了百分之八十"
    assert normalize_numbers("3.1415") == "三点一四一五"
    assert normalize_numbers("电话是13800138000") == "电话是一三八零零一三八零零零"
    assert normalize_numbers("现在是15:30") == "现在是十五点半"
    assert normalize_numbers("时间是12:00") == "时间是十二点整"
    assert normalize_numbers("时间是12:15") == "时间是十二点十五分"
    assert normalize_numbers("商品标价¥100") == "商品标价一百元"
    assert normalize_numbers("价格是$50") == "价格是五十美元"
    assert normalize_numbers("概率是1/2") == "概率是二分之一"
    assert normalize_numbers("2026年11月23日") == "二零二六年十一月二十三日"
    assert normalize_numbers("第1名和第2名") == "第一名和第二名"
    assert normalize_numbers("总数是10000个") == "总数是一万个"
    assert normalize_numbers("最高可达999999") == "最高可达九十九万九千九百九十九"
    assert normalize_numbers("长卡号1234567") == "长卡号一二三四五六七"
    assert normalize_numbers("耗时0.015秒") == "耗时零点零一五秒"
    assert normalize_numbers("准确率99.9%") == "准确率百分之九十九点九"
    assert normalize_numbers("气温35.5度") == "气温三十五点五度"
    # Full text normalization
    res = normalize_text("你好，世界！2026年欢迎您。")
    assert "二零二六" in res
    assert "，" not in res  # converted to half-width
    assert "," in res

    # Traditional to simplified Chinese conversion
    trad = normalize_text("歡迎試用繁體中文轉換！")
    assert "欢迎试用" in trad and "!" in trad

    # Negative and large integer conversions
    assert num_to_chinese_int(-42) == "负四十二"
    assert num_to_chinese_int(100000000) == "一亿"
    assert num_to_chinese_int(1000000000000) == "一兆"
    assert normalize_numbers("负15度") == "负十五度"

    # Punctuation collapsing and dialogue quotation
    assert normalize_punctuation("你好，，，世界！！！？？？。。。") == "你好,世界!?."
    assert normalize_punctuation('她说：“好的——没问题……”') == '她说:"好的——没问题…"'
    assert normalize_text("") == ""

def test_pinyin_split():
    # hao3 -> h, ao, 3
    init, fin, tone = split_pinyin("hao3")
    assert init == "h"
    assert fin == "ao"
    assert tone == 3

    # ai4 -> "", ai, 4
    init, fin, tone = split_pinyin("ai4")
    assert init == ""
    assert fin == "ai"
    assert tone == 4

    # ju2 -> j, v, 2
    init, fin, tone = split_pinyin("ju2")
    assert init == "j"
    assert fin == "v"
    assert tone == 2

    # yue4 -> y, ve, 4
    init, fin, tone = split_pinyin("yue4")
    assert init == "y"
    assert fin == "ve"
    assert tone == 4

    # zhi1 -> zh, ir, 1 (retroflex apical vowel)
    init, fin, tone = split_pinyin("zhi1")
    assert init == "zh" and fin == "ir" and tone == 1

    # zi1 -> z, iz, 1 (dental apical vowel)
    init, fin, tone = split_pinyin("zi1")
    assert init == "z" and fin == "iz" and tone == 1

    # er4 -> "", er, 4 (rhotic r-colored vowel)
    init, fin, tone = split_pinyin("er4")
    assert init == "" and fin == "er" and tone == 4

    # quan2 -> q, van, 2 (umlaut after j/q/x with -an)
    init, fin, tone = split_pinyin("quan2")
    assert init == "q" and fin == "van" and tone == 2

    # Zero-initial semivowels w and y
    init, fin, tone = split_pinyin("wu3")
    assert init == "w" and fin == "u" and tone == 3
    init, fin, tone = split_pinyin("yi1")
    assert init == "y" and fin == "i" and tone == 1
    init, fin, tone = split_pinyin("yu3")
    assert init == "y" and fin == "v" and tone == 3


def test_tone_sandhi():
    # 3-3 sandhi: 你好 (3, 3) -> (2, 3)
    p = g2p("你好")
    # n (2), i (2), h (3), ao (3)
    assert p[0] == ("n", 2)
    assert p[1] == ("i", 2)
    assert p[2] == ("h", 3)
    assert p[3] == ("ao", 3)

    # 一 sandhi
    # 一个 -> yí gè (tone 2 before tone 4)
    p_yige = g2p("一个")
    assert p_yige[0] == ("y", 2)
    assert p_yige[1] == ("i", 2)

    # 一天 -> yì tiān (tone 4 before tone 1)
    p_yitian = g2p("一天")
    assert p_yitian[0] == ("y", 4)
    assert p_yitian[1] == ("i", 4)
    # 一条 -> yì tiáo (tone 4 before tone 2)
    p_yitiao = g2p("一条")
    assert p_yitiao[0] == ("y", 4) and p_yitiao[1] == ("i", 4)

    # 一起 -> yì qǐ (tone 4 before tone 3)
    p_yiqi = g2p("一起")
    assert p_yiqi[0] == ("y", 4) and p_yiqi[1] == ("i", 4)

    # 不 sandhi
    # 不是 -> bú shì (tone 2 before tone 4)
    p_bushi = g2p("不是")
    assert p_bushi[0] == ("b", 2)
    assert p_bushi[1] == ("u", 2)

    # 不好 -> bù hǎo (tone 4 before tone 3)
    p_buhao = g2p("不好")
    assert p_buhao[0] == ("b", 4)
    assert p_buhao[1] == ("u", 4)

    # 词尾轻声词与助词
    # 好的 -> hǎo de (tone 5 for 的)
    p_haode = g2p("好的")
    assert p_haode[2] == ("d", 5)
    assert p_haode[3] == ("e", 5)

    # 叠词轻声
    # 看看 -> kàn kan (second 看 is tone 5)
    p_kankan = g2p("看看")
    assert p_kankan[0] == ("k", 4)
    assert p_kankan[1] == ("an", 4)
    assert p_kankan[2] == ("k", 5)
    assert p_kankan[3] == ("an", 5)

    # 序数中的“一”保持原调 tone 1
    # 第一 -> dì yī
    p_diyi = g2p("第一")
    assert p_diyi[2] == ("y", 1)
    assert p_diyi[3] == ("i", 1)


    # 序数后接词语时的“一”仍保持原调 tone 1
    # 第一天 -> dì yī tiān
    p_diyitian = g2p("第一天")
    assert p_diyitian[2:4] == [("y", 1), ("i", 1)]

    # 动词重叠式 A-一-A 中的“一”读轻声 (tone 5)
    # 看一看 -> kàn yi kàn
    p_kanyikan = g2p("看一看")
    assert p_kanyikan[2:4] == [("y", 5), ("i", 5)]
    # 走一走 -> zǒu yi zǒu
    p_zouyizou = g2p("走一走")
    assert p_zouyizou[2:4] == [("y", 5), ("i", 5)]
    # 试一试 -> shì yi shì
    p_shiyishi = g2p("试一试")
    assert p_shiyishi[2:4] == [("y", 5), ("i", 5)]

    # 反复问句与重叠式 A-不-A 中的“不”读轻声 (tone 5)
    # 好不好 -> hǎo bu hǎo
    p_haobuhao = g2p("好不好")
    assert p_haobuhao[2:4] == [("b", 5), ("u", 5)]
    # 是不是 -> shì bu shì
    p_shibushi = g2p("是不是")
    assert p_shibushi[2:4] == [("b", 5), ("u", 5)]
    # 行不行 -> xíng bu xíng
    p_xingbuxing = g2p("行不行")
    assert p_xingbuxing[2:4] == [("b", 5), ("u", 5)]
    # 去不去 -> qù bu qù
    p_qubuqu = g2p("去不去")
    assert p_qubuqu[2:4] == [("b", 5), ("u", 5)]
    # 对不对 -> duì bu duì
    p_duibudui = g2p("对不对")
    assert p_duibudui[2:4] == [("b", 5), ("u", 5)]

    # 语气助词“啦”与“嘛”读轻声 (tone 5)
    p_haola = g2p("好啦")
    assert p_haola[2:4] == [("l", 5), ("a", 5)]
    p_jiushima = g2p("就是嘛")
    assert p_jiushima[4:6] == [("m", 5), ("a", 5)]
    # 3字连读三声变调（2, 2, 3）
    p_zhan = g2p("展览馆")
    assert [t[1] for t in p_zhan] == [2, 2, 2, 2, 3, 3]

    # 亲属称谓叠词轻声
    p_mama = g2p("妈妈")
    assert p_mama[2:] == [("m", 5), ("a", 5)]

    # 日历与序数中的“一”保持原调 tone 1
    for cal in ("周一", "初一", "礼拜一"):
        assert g2p(cal)[-2:] == [("y", 1), ("i", 1)], f"{cal} must maintain tone 1"

    # 数词叠字豁免轻声 vs 普通叠词轻声
    p_sansan = g2p("三三两两")
    assert p_sansan[2:4] == [("s", 1), ("an", 1)], "数词叠字三三不应变轻声"
    assert p_sansan[6:] == [("l", 5), ("iang", 5)], "非数词叠词两两第二字应变轻声"

    # 动态助词与名词后缀轻声 (着, 过, 头, 子)
    assert g2p("看着")[-2:] == [("zh", 5), ("e", 5)]
    assert g2p("走过")[-2:] == [("g", 5), ("uo", 5)]
    assert g2p("石头")[-2:] == [("t", 5), ("ou", 5)]
    assert g2p("屋子")[-2:] == [("z", 5), ("iz", 5)]

    # 空输入边界保护
    assert apply_tone_sandhi([]) == []

def test_phonemize():
    p = phonemize("你好，中国！")
    assert p.tokens[0] == BOS
    assert p.tokens[-1] == EOS
    assert len(p.ids) == len(p.tokens)
    assert len(p.tones) == len(p.tokens)
    assert len(p.stress) == len(p.tokens)
    assert len(p) == len(p.tokens)
    assert all(s in (0, 1, 2, 3, 4, 5) for s in p.stress)

    # Test minimal pairs distinguishability
    p_ma1 = phonemize("妈")
    p_ma4 = phonemize("骂")
    assert p_ma1.stress != p_ma4.stress

    p_lu = phonemize("路")
    p_lv = phonemize("绿")
    assert p_lu.tokens != p_lv.tokens

    p_si = phonemize("四")
    p_shi = phonemize("十")
    assert p_si.tokens != p_shi.tokens
    assert "s" in p_si.tokens and "iz" in p_si.tokens
    assert "sh" in p_shi.tokens and "ir" in p_shi.tokens

    p_lan = phonemize("蓝")
    p_nan = phonemize("南")
    assert p_lan.tokens != p_nan.tokens
    assert "l" in p_lan.tokens and "n" in p_nan.tokens

    p_yin = phonemize("音")
    p_ying = phonemize("英")
    assert p_yin.tokens != p_ying.tokens
    assert "in" in p_yin.tokens and "ing" in p_ying.tokens

    # 疑问语气助词与标点
    p_chi = phonemize("你吃了吗？")
    assert p_chi.tokens == ('<bos>', 'n', 'i', 'ch', 'ir', 'l', 'e', 'm', 'a', '?', '<eos>')
    assert p_chi.tones == (0, 3, 3, 1, 1, 5, 5, 5, 5, 0, 0)


def test_nothing_to_pronounce():
    with pytest.raises(NothingToPronounce):
        phonemize("   ")

    with pytest.raises(NothingToPronounce):
        phonemize("??? !!! ...")

def test_corpus_generation_phoneme_coverage():
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.build_text_zh import generate_chinese_sentences

    sentences = generate_chinese_sentences(count=80, seed=20261122)
    assert len(sentences) == 80
    assert len({s["text"] for s in sentences}) == 80

    all_tokens = set()
    for s in sentences:
        p = phonemize(s["text"])
        assert len(p.ids) > 0
        all_tokens.update(p.tokens)

    # 1. All 23 Mandarin initials strictly covered
    from tiny_voca_zh.text import INITIALS
    missing_inits = set(INITIALS) - all_tokens
    assert not missing_inits, f"Missing initials in generated corpus: {missing_inits}"

    # 2. Key reachable finals (monophthongs, diphthongs, nasals, apical vowels, er) covered
    key_finals = [
        "a", "o", "e", "i", "u", "v",
        "ai", "ei", "ao", "ou",
        "ia", "ie", "iao", "iu",
        "ua", "uo", "uai", "ui",
        "an", "en", "ang", "eng", "ong",
        "ian", "in", "iang", "ing", "iong",
        "uan", "un", "uang",
        "er", "ir", "iz"
    ]
    missing_finals = set(key_finals) - all_tokens
    assert not missing_finals, f"Missing key finals in generated corpus: {missing_finals}"

    # 3. Split distribution (90% train, 5% validation, 5% test)
    splits = [s["split"] for s in sentences]
    train_ratio = splits.count("train") / len(splits)
    val_ratio = splits.count("validation") / len(splits)
    test_ratio = splits.count("test") / len(splits)
    assert abs(train_ratio - 0.90) <= 0.05
    assert abs(val_ratio - 0.05) <= 0.02
    assert abs(test_ratio - 0.05) <= 0.02
def test_persona_sample_dialogue_phonemization():
    from tiny_voca_zh.text import UNK

    dialogues = {
        "F1": "你好，欢迎使用汉语超轻量级语音合成系统。",
        "M1": "早上好！请问今天下午两点半的跨国视频会议准备得怎么样了？",
        "F2": "职场如战场，决策需要理智与远见。无论面对多大压力，保持沉稳才是取胜之道。",
        "F3": "今天天气真好呀，阳光明媚，微风轻拂，我们一起去公园散步吧！",
    }

    for voice, text in dialogues.items():
        p = phonemize(text)
        assert UNK not in p.tokens, f"Expected no UNK tokens for voice {voice}"
        assert p.tokens[0] == BOS and p.tokens[-1] == EOS
        assert len(p.ids) == len(p.tokens)
        assert len(p.stress) == len(p.tokens)
        assert all(0 <= s <= 5 for s in p.stress)
        assert set(p.stress).issuperset({1, 2, 3, 4}), f"All 4 lexical tones must be present in {voice} dialogue"
    # Particle tone reduction check on F3
    p_f3 = phonemize(dialogues["F3"])
    assert 5 in p_f3.stress  # Particles like "呀" and "吧" must reduce to neutral tone (5)
    # Extended realistic dialogues containing numbers, currency, dates, and percentages
    extended_dialogues = {
        "F2": "截至2026年11月，公司年营业额增长了38.5%，净利润超过5000万元。",
        "F3": "哇，这家奶茶店只要15元一杯，第二杯半价只要7.5元，好划算呀！",
    }
    p_ext_f2 = phonemize(extended_dialogues["F2"])
    p_ext_f3 = phonemize(extended_dialogues["F3"])
    assert UNK not in p_ext_f2.tokens and UNK not in p_ext_f3.tokens
    assert p_ext_f2.tokens[0] == BOS and p_ext_f2.tokens[-1] == EOS
    assert p_ext_f3.tokens[0] == BOS and p_ext_f3.tokens[-1] == EOS
    assert set(p_ext_f2.stress).issuperset({1, 2, 3, 4})
    assert set(p_ext_f3.stress).issuperset({1, 2, 3, 4, 5})
def test_build_text_zh_cli_main(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.build_text_zh import main as build_main

    out_file = tmp_path / "corpus.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_text_zh.py",
            "--output", str(out_file),
            "--count", "40",
            "--seed", "12345",
        ],
    )
    build_main()
    assert out_file.exists()
    lines = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 40
    assert len({r["id"] for r in lines}) == 40
    assert len({r["text"] for r in lines}) == 40
    splits = {r["split"] for r in lines}
    assert "train" in splits and "validation" in splits and "test" in splits
    for r in lines:
        assert r["id"].startswith("zh_")
        assert r["character_count"] == len(r["text"])
        assert r["category"] == "conversational"


def test_polyphone_disambiguation_and_phonological_contrasts():
    # 1. Contextual polyphone (多音字) disambiguation
    p_yh = phonemize("银行")
    p_xz = phonemize("行走")
    assert ("h", "ang") == (p_yh.tokens[3], p_yh.tokens[4])
    assert ("x", "ing") == (p_xz.tokens[1], p_xz.tokens[2])

    p_zy = phonemize("重要")
    p_cx = phonemize("重新")
    assert p_zy.tokens[1:3] == ("zh", "ong") and p_zy.stress[1] == 4
    assert p_cx.tokens[1:3] == ("ch", "ong") and p_cx.stress[1] == 2

    p_zd = phonemize("长大")
    p_cj = phonemize("长江")
    assert p_zd.tokens[1:3] == ("zh", "ang") and p_zd.stress[1] == 3
    assert p_cj.tokens[1:3] == ("ch", "ang") and p_cj.stress[1] == 2

    p_yy = phonemize("音乐")
    p_kl = phonemize("快乐")
    assert p_yy.tokens[3:5] == ("y", "ve") and p_yy.stress[3] == 4
    assert p_kl.tokens[3:5] == ("l", "e") and p_kl.stress[3] == 4

    # 2. Anterior vs Posterior Nasals (前鼻音 vs 后鼻音)
    p_gan = phonemize("干")
    p_gang = phonemize("刚")
    assert p_gan.tokens == ("<bos>", "g", "an", "<eos>")
    assert p_gang.tokens == ("<bos>", "g", "ang", "<eos>")

    p_ben = phonemize("奔")
    p_beng = phonemize("崩")
    assert p_ben.tokens == ("<bos>", "b", "en", "<eos>")
    assert p_beng.tokens == ("<bos>", "b", "eng", "<eos>")

    # 3. Dental sibilants vs Retroflex (平舌音 vs 翘舌音)
    p_zao = phonemize("早")
    p_zhao = phonemize("找")
    assert p_zao.tokens == ("<bos>", "z", "ao", "<eos>")
    assert p_zhao.tokens == ("<bos>", "zh", "ao", "<eos>")

    p_cao = phonemize("草")
    p_chao = phonemize("吵")
    assert p_cao.tokens == ("<bos>", "c", "ao", "<eos>")
    assert p_chao.tokens == ("<bos>", "ch", "ao", "<eos>")

    p_san = phonemize("三")
    p_shan = phonemize("山")
    assert p_san.tokens == ("<bos>", "s", "an", "<eos>")
    assert p_shan.tokens == ("<bos>", "sh", "an", "<eos>")

    # 4. Rhotic er-hua vowel (儿化音)
    p_huaer = phonemize("花儿")
    assert p_huaer.tokens == ("<bos>", "h", "ua", "er", "<eos>")
def test_traditional_chinese_conversion_and_extended_normalization():
    # 1. Traditional Chinese to Simplified Chinese conversion in phonemize
    t_trad = "歡迎使用漢語超輕量級語音合成系統。"
    t_simp = "欢迎使用汉语超轻量级语音合成系统。"
    p_trad = phonemize(t_trad)
    p_simp = phonemize(t_simp)
    assert p_trad.tokens == p_simp.tokens
    assert p_trad.stress == p_simp.stress
    assert p_trad.ids == p_simp.ids

    # 2. Traditional text characters across vocabulary
    t_conv1 = phonemize("發財")
    t_conv2 = phonemize("发财")
    assert t_conv1.tokens == t_conv2.tokens

    t_taiwan1 = phonemize("臺灣")
    t_taiwan2 = phonemize("台湾")
    assert t_taiwan1.tokens == t_taiwan2.tokens

    # 3. Multiple punctuation collapsing and special symbol filtering
    assert normalize_punctuation("你好！！！世界？？？真好。。。") == "你好!世界?真好."
    assert normalize_text("你好，，，世界！！！") == "你好,世界!"
    assert normalize_text("语音测试 § © ¢ 完毕！") == "语音测试    完毕!"
    # Downstream phonemize strips whitespace and handles equivalent content
    assert phonemize("语音测试 § © ¢ 完毕！").tokens == phonemize("语音测试完毕！").tokens

    # 4. Large number section representation
    assert num_to_chinese_int(0) == "零"
    assert num_to_chinese_int(10) == "十"
    assert num_to_chinese_int(105) == "一百零五"
    assert num_to_chinese_int(1005) == "一千零五"
    assert num_to_chinese_int(100000000) == "一亿"
    assert normalize_numbers("￥50") == "五十元"
    assert normalize_numbers("120.50元") == "一百二十点五零元"


def test_pinyin_split_apical_vowels_and_phonemized_invariants():
    from tiny_voca_zh.g2p import split_pinyin
    from tiny_voca_zh.text import phonemize, UNK, SYMBOL_TO_ID

    # 1. split_pinyin edge cases: empty, neutral tone with 0 or missing digit
    assert split_pinyin("") == ("", "", 0)
    assert split_pinyin("de") == ("d", "e", 5)
    assert split_pinyin("ma0") == ("m", "a", 5)

    # 2. Medials and initial w / y expansions
    assert split_pinyin("wen4") == ("w", "en", 4)
    assert split_pinyin("yue4") == ("y", "ve", 4)

    # 3. Apical vowels (舌尖元音): zhi/chi/shi/ri -> ir; zi/ci/si -> iz
    assert split_pinyin("zhi1") == ("zh", "ir", 1)
    assert split_pinyin("chi2") == ("ch", "ir", 2)
    assert split_pinyin("shi4") == ("sh", "ir", 4)
    assert split_pinyin("ri4") == ("r", "ir", 4)
    assert split_pinyin("zi3") == ("z", "iz", 3)
    assert split_pinyin("ci2") == ("c", "iz", 2)
    assert split_pinyin("si4") == ("s", "iz", 4)

    # 4. Umlauts with l, n, j, q, x
    assert split_pinyin("lü4") == ("l", "v", 4)
    assert split_pinyin("nü3") == ("n", "v", 3)
    assert split_pinyin("ju1") == ("j", "v", 1)
    assert split_pinyin("qu4") == ("q", "v", 4)
    assert split_pinyin("xue2") == ("x", "ve", 2)
    assert split_pinyin("quan1") == ("q", "van", 1)
    assert split_pinyin("xun2") == ("x", "vn", 2)

    # 5. Compound finals: iu (iou), ui (uei), un (uen)
    assert split_pinyin("liu4") == ("l", "iu", 4)
    assert split_pinyin("gui3") == ("g", "ui", 3)
    assert split_pinyin("lun2") == ("l", "un", 2)

    # 6. Phonemized container properties and invariant lengths
    p = phonemize("你好！")
    assert len(p) == len(p.tokens) == len(p.ids) == len(p.stress) == len(p.tones)
    assert p.stress == p.tones
    assert p.tokens[0] == "<bos>" and p.tokens[-1] == "<eos>"
    assert p.ids[0] == SYMBOL_TO_ID["<bos>"] and p.ids[-1] == SYMBOL_TO_ID["<eos>"]
    assert p.stress[0] == 0 and p.stress[-1] == 0
def test_text_normalization_multi_section_and_currency_invariants():
    from tiny_voca_zh.tn import (
        num_to_chinese_section,
        num_to_chinese_int,
        normalize_numbers,
        normalize_text,
    )
    from tiny_voca_zh.text import phonemize

    # 1. num_to_chinese_section exact 4-digit conversions
    assert num_to_chinese_section("0") == ""
    assert num_to_chinese_section("0000") == ""
    assert num_to_chinese_section("0005") == "五"
    assert num_to_chinese_section("0105") == "一百零五"
    assert num_to_chinese_section("1005") == "一千零五"
    assert num_to_chinese_section("1015") == "一千零一十五"
    assert num_to_chinese_section("10") == "十"

    # 2. num_to_chinese_int boundary and large integer values
    assert num_to_chinese_int(0) == "零"
    assert num_to_chinese_int(5) == "五"
    assert num_to_chinese_int(10) == "十"
    assert num_to_chinese_int(15) == "十五"
    assert num_to_chinese_int(105) == "一百零五"
    assert num_to_chinese_int(1005) == "一千零五"
    assert num_to_chinese_int(10005) == "一万五"
    assert num_to_chinese_int(100000005) == "一亿零五"

    # 3. normalize_numbers currency, fractions, percentages, and time
    assert normalize_numbers("¥128.5") == "一百二十八点五元"
    assert normalize_numbers("$0.99") == "零点九九美元"
    assert normalize_numbers("08:05") == "八点五分"
    assert normalize_numbers("23:59") == "二十三点五十九分"
    assert normalize_numbers("3/4") == "四分之三"
    assert normalize_numbers("0.5%") == "百分之零点五"
    assert normalize_numbers("100%") == "百分之一百"

    # 4. normalize_text end-to-end integration and phonemization
    raw = "2026年11月，原价$99.5，特价¥49.9（折扣率50%），欲購從速！"
    norm = normalize_text(raw)
    assert norm == "二零二六年十一月,原价九十九点五美元,特价四十九点九元(折扣率百分之五十),欲购从速!"
    p = phonemize(norm)
    assert len(p) > 0
    assert p.tokens[0] == "<bos>" and p.tokens[-1] == "<eos>"
def test_pinyin_zero_initials_and_ascii_umlaut_variants():
    from tiny_voca_zh.g2p import split_pinyin

    # 1. Zero initial (零声母) syllables
    assert split_pinyin("ai4") == ("", "ai", 4)
    assert split_pinyin("ou1") == ("", "ou", 1)
    assert split_pinyin("an1") == ("", "an", 1)
    assert split_pinyin("ang2") == ("", "ang", 2)
    assert split_pinyin("er2") == ("", "er", 2)
    assert split_pinyin("e2") == ("", "e", 2)
    assert split_pinyin("a1") == ("", "a", 1)

    # 2. ASCII colon umlauts (u: -> v) and Unicode ü
    assert split_pinyin("lu:4") == ("l", "v", 4)
    assert split_pinyin("nu:3") == ("n", "v", 3)
    assert split_pinyin("lü4") == ("l", "v", 4)
    assert split_pinyin("nü3") == ("n", "v", 3)

    # 3. Neutral tone representations (trailing 0, 5, or omitted digit)
    assert split_pinyin("ba0") == ("b", "a", 5)
    assert split_pinyin("ba5") == ("b", "a", 5)
    assert split_pinyin("ba") == ("b", "a", 5)

    # 4. Semi-vowel initial vs compound final phonology
    assert split_pinyin("wei4") == ("w", "ei", 4)
    assert split_pinyin("dui4") == ("d", "ui", 4)
    assert split_pinyin("shui3") == ("sh", "ui", 3)
    assert split_pinyin("wo3") == ("w", "o", 3)
    assert split_pinyin("yi1") == ("y", "i", 1)
    assert split_pinyin("yu3") == ("y", "v", 3)
    assert split_pinyin("yuan2") == ("y", "van", 2)


def test_text_normalization_punctuation_brackets_and_collapse_invariants():
    from tiny_voca_zh.tn import normalize_punctuation, normalize_text
    from tiny_voca_zh.text import phonemize

    # 1. Punctuation collapse & bracket normalization
    raw_punct = "《三体》【科幻小说】（刘慈欣）：好书！！！真的？？？。。。是的，，"
    norm_p = normalize_punctuation(raw_punct)
    assert "《" not in norm_p and "》" not in norm_p
    assert "【" not in norm_p and "】" not in norm_p
    assert "!" in norm_p and "!!!" not in norm_p
    assert "?" in norm_p and "???" not in norm_p
    assert "." in norm_p and "..." not in norm_p
    assert "," in norm_p and ",," not in norm_p

    # 2. Chinese enumeration commas and range dashes
    raw_list = "苹果、香蕉、橙子～西瓜-哈密瓜"
    norm_list = normalize_punctuation(raw_list)
    assert "、" not in norm_list
    assert norm_list == "苹果,香蕉,橙子—西瓜—哈密瓜"

    # 3. Stripping unsupported noisy symbols and emojis
    noisy = "特价@关注#微信群😀！"
    norm_noisy = normalize_punctuation(noisy)
    assert "@" not in norm_noisy and "#" not in norm_noisy and "😀" not in norm_noisy
    assert norm_noisy == "特价关注微信群!"

    # 4. End-to-end phonemization of mixed currency, discount, and collapsed punctuation
    p = phonemize("【促销】原价¥99.9，现打5折！！！")
    assert p.tokens[0] == "<bos>" and p.tokens[-1] == "<eos>"
    assert len(p.tokens) == len(p.ids) == len(p.stress) == len(p.tones)
    assert "(" in p.tokens and ")" in p.tokens
    assert "!" in p.tokens and "," in p.tokens
    # All punctuation tokens have stress == 0
    for tok, str_val in zip(p.tokens, p.stress):
        if tok in (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…", "<bos>", "<eos>"):
            assert str_val == 0


def test_g2p_tone_sandhi_multi_syllable_and_apical_chains():
    from tiny_voca_zh.g2p import g2p, split_pinyin
    from tiny_voca_zh.text import phonemize

    # 1. Multi-syllable consecutive 3rd tone sandhi chain
    # 岂有此理: (3, 3, 3, 3) -> (2, 2, 2, 3)
    p_idiom = g2p("岂有此理")
    idiom_tones = [t for _, t in p_idiom]
    assert idiom_tones == [2, 2, 2, 2, 2, 2, 3, 3]
    # Check apical vowel in '此' (c + iz)
    assert p_idiom[4:6] == [("c", 2), ("iz", 2)]

    # 2. Apical vowel chains in retroflex classical phrases
    p_zhi = g2p("知之为知之")
    # All instances of '知' and '之' must map to initial 'zh' and apical final 'ir'
    assert p_zhi[0:2] == [("zh", 1), ("ir", 1)]
    assert p_zhi[2:4] == [("zh", 1), ("ir", 1)]
    assert p_zhi[4:6] == [("w", 2), ("ei", 2)]
    assert p_zhi[6:8] == [("zh", 1), ("ir", 1)]
    assert p_zhi[8:10] == [("zh", 1), ("ir", 1)]

    # 3. Contextual sandhi: '一' in phrase-final position vs '不' before tone 4
    # 合二为一: '一' is phrase-final, maintains tone 1
    p_heyi = g2p("合二为一")
    assert p_heyi[-2:] == [("y", 1), ("i", 1)]

    # 不去？: '不' is followed by '去' (tone 4), becomes tone 2
    p_buqu = g2p("不去？")
    assert p_buqu[0:2] == [("b", 2), ("u", 2)]

    # 去不去？: A-不-A 重叠反问式，'不'读轻声 (tone 5)
    p_qubuqu = g2p("去不去？")
    assert p_qubuqu[2:4] == [("b", 5), ("u", 5)]

    # 要不，: '不' followed by punctuation, maintains tone 4
    p_yaobu = g2p("要不，")
    assert p_yaobu[2:4] == [("b", 4), ("u", 4)]

    # 4. Complex compound final split_pinyin coverage
    compound_cases = [
        ("jiong1", ("j", "iong", 1)),
        ("xue2", ("x", "ve", 2)),
        ("yue4", ("y", "ve", 4)),
        ("yun2", ("y", "vn", 2)),
        ("quan2", ("q", "van", 2)),
        ("chuang1", ("ch", "uang", 1)),
        ("zhuang1", ("zh", "uang", 1)),
        ("shuang1", ("sh", "uang", 1)),
        ("weng1", ("w", "eng", 1)),
        ("yong3", ("y", "ong", 3)),
    ]
    for py, expected in compound_cases:
        assert split_pinyin(py) == expected, f"split_pinyin mismatch for {py}"

    # 5. End-to-end phonemization invariant check on apical phrase
    ph = phonemize("知之为知之，不知为不知，是知也。")
    assert ph.tokens[0] == "<bos>" and ph.tokens[-1] == "<eos>"
    assert len(ph.tokens) == len(ph.ids) == len(ph.stress) == len(ph.tones)
    assert ph.stress[0] == 0 and ph.stress[-1] == 0
    # Commas and period get stress 0
    for tok, s in zip(ph.tokens, ph.stress):
        if tok in (",", "."):
            assert s == 0


def test_normalize_decimal_or_int_robustness():
    from tiny_voca_zh.tn import normalize_decimal_or_int

    # 1. Leading dot (omitted zero integer part)
    assert normalize_decimal_or_int(".5") == "零点五"
    assert normalize_decimal_or_int(".125") == "零点一二五"
    assert normalize_decimal_or_int("-.5") == "负零点五"

    # 2. Trailing dot (omitted decimal part)
    assert normalize_decimal_or_int("5.") == "五"
    assert normalize_decimal_or_int("100.") == "一百"

    # 3. Empty or whitespace string fallback
    assert normalize_decimal_or_int("") == "零"
    assert normalize_decimal_or_int("   ") == "零"

    # 4. Standard integers and signed numbers
    assert normalize_decimal_or_int("0") == "零"
    assert normalize_decimal_or_int("42") == "四十二"
    assert normalize_decimal_or_int("-42") == "负四十二"
    assert normalize_decimal_or_int("0.05") == "零点零五"
    assert normalize_decimal_or_int("-0.05") == "负零点零五"
def test_normalize_numbers_temperature_negative_and_decimal_enhancements():
    from tiny_voca_zh.tn import normalize_numbers, normalize_text
    from tiny_voca_zh.text import phonemize

    # 1. Temperature expressions (Celsius ℃ and °C, including sub-zero)
    assert normalize_numbers("今天气温25℃") == "今天气温二十五摄氏度"
    assert normalize_numbers("夜间最低-5°C") == "夜间最低零下五摄氏度"
    assert normalize_numbers("极寒-38.5℃") == "极寒零下三十八点五摄氏度"
    assert normalize_numbers("体温36.5°c") == "体温三十六点五摄氏度"
    assert normalize_numbers("冰点0℃") == "冰点零摄氏度"

    # 2. Currency with negative sign or omitted zero integer part
    assert normalize_numbers("亏损-¥50") == "亏损负五十元"
    assert normalize_numbers("微额¥.5") == "微额零点五元"
    assert normalize_numbers("净亏-$20") == "净亏负二十美元"
    assert normalize_numbers("优惠$.99") == "优惠零点九九美元"

    # 3. Percentages with negative sign or leading dot
    assert normalize_numbers("回撤-20%") == "回撤负百分之二十"
    assert normalize_numbers("小幅增长.5%") == "小幅增长百分之零点五"
    assert normalize_numbers("下调-.5%") == "下调负百分之零点五"
    assert normalize_numbers("基准-0.25%") == "基准负百分之零点二五"

    # 4. Decimal expressions with sign or omitted zero integer
    assert normalize_numbers("浮点数.5") == "浮点数零点五"
    assert normalize_numbers("负小数-0.25") == "负小数负零点二五"
    assert normalize_numbers("负小数-.25") == "负小数负零点二五"
    assert normalize_numbers("圆周率3.1415") == "圆周率三点一四一五"

    # 5. Negative integers vs subtraction / hyphens
    assert normalize_numbers("温度-5度") == "温度负五度"
    assert normalize_numbers("低至-100米") == "低至负一百米"
    assert normalize_numbers("差值5-3") == "差值五-三"

    # 6. End-to-end normalization and phonemization integration
    norm_temp = normalize_text("今天最高25℃，夜间降至-5°C，相对湿度80%。")
    assert "摄氏度" in norm_temp and "零下五摄氏度" in norm_temp and "百分之八十" in norm_temp
    ph = phonemize(norm_temp)
    assert len(ph.tokens) > 10
    assert ph.tokens[0] == "<bos>" and ph.tokens[-1] == "<eos>"
