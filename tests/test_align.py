import numpy as np
import pytest
import torch

from tiny_voca_zh.align import (
    AlignmentSettings,
    VOICED_PHONES,
    _align_chars_dp,
    _char_pinyin_base,
    _compute_frame_energy,
    _find_energy_valley,
    align_audio_durations,
    ctc_viterbi,
    path_to_durations,
    quality_probe,
)
from tiny_voca_zh.config import Config
from tiny_voca_zh.text import phonemize


def test_ctc_viterbi_and_durations():
    # 5 frames, vocab 4
    # labels: [1, 2]
    # log_probs shape: [5, 4]
    log_probs = np.full((5, 4), -10.0)
    # frame 0: blank (0)
    log_probs[0, 0] = 0.0
    # frame 1: token 1
    log_probs[1, 1] = 0.0
    # frame 2: token 1
    log_probs[2, 1] = 0.0
    # frame 3: token 2
    log_probs[3, 2] = 0.0
    # frame 4: blank (0)
    log_probs[4, 0] = 0.0

    labels = [1, 2]
    path = ctc_viterbi(log_probs, labels, blank=0)
    assert len(path) == 5

    durations = path_to_durations(path, num_tokens=len(labels), target_frames=5)
    assert len(durations) == 2
    assert sum(durations) == 5
    assert all(d >= 1 for d in durations)

    # 2. ctc_viterbi error checking
    with pytest.raises(ValueError, match="no labels to align"):
        ctc_viterbi(log_probs, [])


    # 3. path_to_durations exact frame sum conservation and minimal frame invariant
    d_expanded = path_to_durations(path, num_tokens=2, target_frames=12)
    assert len(d_expanded) == 2 and sum(d_expanded) == 12 and all(d >= 1 for d in d_expanded)

    d_contracted = path_to_durations(path, num_tokens=2, target_frames=3)
    assert len(d_contracted) == 2 and sum(d_contracted) == 3 and all(d >= 1 for d in d_contracted)

    # 4. _char_pinyin_base normalization
    assert _char_pinyin_base("汉") == "han"
    assert _char_pinyin_base("Z") == "z"
    assert _char_pinyin_base("！") == "！"
def test_align_chars_dp():
    text_chars = ["今", "天", "天", "气", "好"]
    whisper_chars = [
        {"char": "今", "start": 10, "end": 20},
        {"char": "天", "start": 20, "end": 30},
        {"char": "气", "start": 40, "end": 50},
        {"char": "好", "start": 50, "end": 60},
    ]
    res = _align_chars_dp(text_chars, whisper_chars, lead_f=4, trail_f=4, total_frames=80)
    assert len(res) == len(text_chars)
    for r in res:
        assert r["end"] >= r["start"]


def test_align_audio_durations_invariants():
    cfg = Config()
    text = "今天天气真好，我们去公园散步吧。"
    p = phonemize(text)
    tokens = list(p.tokens)

    # 2 seconds of synthetic audio
    total_samples = cfg.sample_rate * 2
    audio = np.sin(2 * np.pi * 220 * np.arange(total_samples) / cfg.sample_rate).astype(np.float32)
    total_frames = int(np.ceil(len(audio) / cfg.hop))

    # Test without ASR model (fallback logic)
    durations = align_audio_durations(audio, cfg.sample_rate, cfg.hop, tokens, text, asr_model=None)

    assert len(durations) == len(tokens)
    assert sum(durations) == total_frames
    assert all(d >= 1 for d in durations)


def test_align_consonant_duration_bounds():
    cfg = Config()
    text = "四是四十是十，十四是十四。"
    p = phonemize(text)
    tokens = list(p.tokens)

    # 3 seconds of synthetic audio (total ~282 frames)
    total_samples = cfg.sample_rate * 3
    audio = np.sin(2 * np.pi * 220 * np.arange(total_samples) / cfg.sample_rate).astype(np.float32)
    total_frames = int(np.ceil(len(audio) / cfg.hop))

    durations = align_audio_durations(audio, cfg.sample_rate, cfg.hop, tokens, text, asr_model=None)
    assert len(durations) == len(tokens)
    assert sum(durations) == total_frames

    # Check that consonants 's' and 'sh' are bounded <= 7 frames
    from tiny_voca_zh.text import CONSONANTS
    for tok, dur in zip(tokens, durations):
        if tok in CONSONANTS:
            assert dur <= 7, f"Consonant {tok} duration {dur} exceeded maximum 7 frames!"

def test_quality_probe():
    tokens = ["<bos>", "j", "in", "t", "ian", ",", "<eos>"]
    durations = [10, 8, 15, 6, 20, 12, 10]
    total_frames = sum(durations)

    # Synthetic prosody [T, 3]
    prosody = np.zeros((total_frames, 3), dtype=np.float32)
    # Voicing: make vowels voiced
    cur_f = durations[0]
    for idx in range(1, len(tokens) - 1):
        tok = tokens[idx]
        dur = durations[idx]
        if tok in ("in", "ian"):
            prosody[cur_f : cur_f + dur, 1] = 1.0
        cur_f += dur

    qc = quality_probe(durations, tokens, prosody=prosody, max_one_frame_ratio=0.01)
    assert qc.total_frames == total_frames
    assert qc.num_tokens == len(tokens)
    assert qc.one_frame_fraction == 0.0
    assert 0.0 <= qc.voicing_flip_accuracy <= 1.0
    assert qc.eos_ratio < 0.25
    assert qc.passed is True

    # Consonant duration limit testing
    qc_consonant_fail = quality_probe(durations, tokens, prosody=prosody, max_consonant_frames=7)
    assert qc_consonant_fail.passed is False
    assert "consonant_frames" in qc_consonant_fail.reason

    qc_consonant_pass = quality_probe(durations, tokens, prosody=prosody, max_consonant_frames=10)
    assert qc_consonant_pass.passed is True


def test_align_chars_dp_pinyin_homophones():
    text_chars = ["再", "见", "的", "人"]
    asr_chars = [
        {"char": "在", "start": 10, "end": 22},
        {"char": "见", "start": 22, "end": 35},
        {"char": "地", "start": 35, "end": 45},
        {"char": "人", "start": 45, "end": 60},
    ]
    res = _align_chars_dp(text_chars, asr_chars, lead_f=4, trail_f=4, total_frames=70)
    assert [(r["start"], r["end"]) for r in res] == [(10, 22), (22, 35), (35, 45), (45, 60)]


def test_align_audio_durations_snaps_punct_to_silence_valleys():
    cfg = Config()
    text = "你好，世界。"
    p = phonemize(text)
    tokens = list(p.tokens)
    # Construct 200 frames: lead silence [0:10], speech [10:70], comma valley [70:105], speech [105:180], trail silence [180:200]
    total_frames = 200
    audio = np.zeros(total_frames * cfg.hop, dtype=np.float32)
    t = np.arange(total_frames * cfg.hop) / cfg.sample_rate
    tone = 0.4 * np.sin(2 * np.pi * 200.0 * t)
    audio[10 * cfg.hop : 70 * cfg.hop] = tone[10 * cfg.hop : 70 * cfg.hop]
    audio[105 * cfg.hop : 180 * cfg.hop] = tone[105 * cfg.hop : 180 * cfg.hop]

    class _MockTok:
        def __init__(self, text, s, e):
            self.text, self.start_sec, self.end_sec = text, s, e

    class _MockRes:
        def __init__(self, toks):
            self.tokens = toks

    from tiny_voca_zh.asr import ASRBackend

    mock_asr = ASRBackend("paraformer", None, "mock")
    # Deliberately give slightly noisy ASR boundaries around the comma and final period
    sec = lambda f: f * cfg.hop / cfg.sample_rate
    mock_tokens = [
        _MockTok("你", sec(10), sec(40)),
        _MockTok("好", sec(40), sec(65)),
        _MockTok("世", sec(98), sec(135)),
        _MockTok("界", sec(135), sec(174)),
    ]
    import tiny_voca_zh.asr as asr_mod

    orig_fn = asr_mod.transcribe_asr
    asr_mod.transcribe_asr = lambda *a, **kw: _MockRes(mock_tokens)
    try:
        durations = align_audio_durations(audio, cfg.sample_rate, cfg.hop, tokens, text, asr_model=mock_asr)
    finally:
        asr_mod.transcribe_asr = orig_fn

    assert sum(durations) == total_frames
    comma_idx = tokens.index(",")
    period_idx = tokens.index(".")
    comma_start = sum(durations[:comma_idx])
    comma_end = comma_start + durations[comma_idx]
    period_start = sum(durations[:period_idx])
    # Comma must capture the silence valley (>= 25 frames, within [68, 107]) and period must sit in trailing silence (>= 178)
    assert durations[comma_idx] >= 25
    assert comma_start >= 68 and comma_end <= 107
    assert period_start >= 178

def test_align_audio_durations_preserves_long_comma_pause():
    cfg = Config()
    text = "你好，世界。"
    p = phonemize(text)
    tokens = list(p.tokens)
    # Construct 260 frames: speech [10:70], 60-frame comma valley [70:130], speech [130:230], trail [230:260]
    total_frames = 260
    audio = np.zeros(total_frames * cfg.hop, dtype=np.float32)
    t = np.arange(total_frames * cfg.hop) / cfg.sample_rate
    tone = 0.4 * np.sin(2 * np.pi * 200.0 * t)
    audio[10 * cfg.hop : 70 * cfg.hop] = tone[10 * cfg.hop : 70 * cfg.hop]
    audio[130 * cfg.hop : 230 * cfg.hop] = tone[130 * cfg.hop : 230 * cfg.hop]

    class _MockTok:
        def __init__(self, text, s, e):
            self.text, self.start_sec, self.end_sec = text, s, e

    class _MockRes:
        def __init__(self, toks):
            self.tokens = toks

    from tiny_voca_zh.asr import ASRBackend
    import tiny_voca_zh.asr as asr_mod

    mock_asr = ASRBackend("paraformer", None, "mock")
    sec = lambda f: f * cfg.hop / cfg.sample_rate
    mock_tokens = [
        _MockTok("你", sec(10), sec(40)),
        _MockTok("好", sec(40), sec(70)),
        _MockTok("世", sec(130), sec(180)),
        _MockTok("界", sec(180), sec(230)),
    ]
    orig_fn = asr_mod.transcribe_asr
    asr_mod.transcribe_asr = lambda *a, **kw: _MockRes(mock_tokens)
    try:
        durations = align_audio_durations(audio, cfg.sample_rate, cfg.hop, tokens, text, asr_model=mock_asr)
    finally:
        asr_mod.transcribe_asr = orig_fn

    comma_idx = tokens.index(",")
    # Must NOT truncate 60-frame real pause down to 36 frames
    assert durations[comma_idx] >= 55, f"Long pause truncated to {durations[comma_idx]} frames"


def test_char_pinyin_base():
    assert _char_pinyin_base("你") == "ni"
    assert _char_pinyin_base("好") == "hao"
    assert _char_pinyin_base("姐") == "jie"
    assert _char_pinyin_base("妹") == "mei"
    assert _char_pinyin_base("A") == "a"
    assert _char_pinyin_base(",") == ","


def test_compute_frame_energy_and_valley():
    total_frames = 50
    hop = 256
    audio = np.zeros(total_frames * hop, dtype=np.float32)
    t = np.arange(total_frames * hop) / 24000
    tone = 0.5 * np.sin(2 * np.pi * 300.0 * t)
    audio[0 : 20 * hop] = tone[0 : 20 * hop]
    audio[35 * hop : 50 * hop] = tone[35 * hop : 50 * hop]

    energy = _compute_frame_energy(audio, hop, total_frames, prosody=None)
    assert len(energy) == total_frames
    assert energy[:20].mean() > energy[20:35].mean()

    valley = _find_energy_valley(energy, lo=15, hi=40, anchor=25.0, threshold=float(energy.mean() - 1.0))
    assert valley is not None
    v_start, v_end = valley
    assert v_start >= 18 and v_end <= 37
    assert v_end - v_start >= 10

def test_align_audio_durations_all_personas():
    cfg = Config()

    persona_cases = [
        ("F1", 245.0, "你好，欢迎使用汉语超轻量级语音合成系统。"),
        ("M1", 180.0, "早上好，今天的跨国视频会议准备得怎么样了？"),
        ("F2", 185.0, "职场如战场，决策需要理智与远见。"),
        ("F3", 285.0, "今天天气真好呀，我们一起去公园散步吧！"),
    ]

    for spk, carrier_hz, text in persona_cases:
        p = phonemize(text)
        tokens = list(p.tokens)
        samples = cfg.sample_rate * 3
        audio = (0.5 * np.sin(2 * np.pi * carrier_hz * np.arange(samples) / cfg.sample_rate)).astype(np.float32)
        total_frames = int(np.ceil(len(audio) / cfg.hop))
        durations = align_audio_durations(audio, cfg.sample_rate, cfg.hop, tokens, text, asr_model=None)
        assert len(durations) == len(tokens), f"Token count mismatch for {spk}"
        assert sum(durations) == total_frames, f"Frame conservation failure for {spk}"
        assert all(d >= 1 for d in durations), f"Duration floor violation for {spk}"
        qc = quality_probe(durations, tokens)
        assert qc.passed, f"Quality probe failed for {spk}: {qc}"
        assert qc.eos_ratio < 0.25
        assert qc.total_frames == total_frames
        # Verify Quality Probe against acoustic prosody features and voicing transitions
        prosody = np.zeros((total_frames, 3), dtype=np.float32)
        prosody[:, 0] = np.log(carrier_hz / cfg.pitch_reference_hz)
        cur = durations[0]
        for idx in range(1, len(tokens) - 1):
            tok = tokens[idx]
            dur = durations[idx]
            if tok in VOICED_PHONES:
                prosody[cur : cur + dur, 1] = 1.0
            cur += dur
        qc_prosody = quality_probe(durations, tokens, prosody=prosody)
        assert qc_prosody.passed, f"Prosody QC probe failed for {spk}: {qc_prosody.reason}"
        assert qc_prosody.voicing_flip_accuracy >= 0.80, f"Expected high voicing flip accuracy for {spk}"
def test_extract_asr_chars_and_fallbacks():
    from tiny_voca_zh.align import _extract_asr_chars
    from tiny_voca_zh.asr import ASRBackend

    sample_rate = 24000
    hop = 256
    audio = np.sin(np.linspace(0, 100, 24000)).astype(np.float32) * 0.1

    # 1. asr_model is None
    assert _extract_asr_chars(None, audio, sample_rate, hop) == []

    # 2. ASRBackend mock with single-char and multi-char tokens
    class MockParaformer:
        def generate(self, input):
            return [{
                "text": "你好 科技",
                "timestamp": [[100, 300], [400, 800]]
            }]

    backend = ASRBackend("paraformer", MockParaformer(), "paraformer-zh")
    chars = _extract_asr_chars(backend, audio, sample_rate, hop)
    assert len(chars) == 4
    assert [c["char"] for c in chars] == ["你", "好", "科", "技"]
    assert all(c["start"] < c["end"] for c in chars)
    assert chars[0]["start"] == int(round(0.1 * 24000 / 256))
    assert chars[1]["end"] == int(round(0.3 * 24000 / 256))

    # 3. Legacy Whisper mock with word timestamps
    class WordMock:
        def __init__(self, word, start, end):
            self.word = word
            self.start = start
            self.end = end

    class SegMock:
        def __init__(self, words):
            self.words = words

    class MockWhisper:
        def transcribe(self, audio_16k, **kwargs):
            return [SegMock([WordMock("早安", 0.2, 0.6), WordMock("世界！", 0.7, 1.2)])], None

    whisper_chars = _extract_asr_chars(MockWhisper(), audio, sample_rate, hop)
    assert [c["char"] for c in whisper_chars] == ["早", "安", "世", "界"]
    assert all(c["start"] < c["end"] for c in whisper_chars)

    # 4. Exception handling fallback returns []
    class FailingModel:
        def generate(self, input):
            raise RuntimeError("OOM")

    failing_backend = ASRBackend("paraformer", FailingModel(), "paraformer-zh")
    assert _extract_asr_chars(failing_backend, audio, sample_rate, hop) == []


def test_align_audio_durations_with_asr_backend_across_personas():
    from tiny_voca_zh.asr import ASRBackend

    sample_rate = 24000
    hop = 256
    persona_cases = [
        ("F1", "标准女声发音流畅。", "标准 女声 发音 流畅"),
        ("M1", "沉稳男声低频扎实。", "沉稳 男声 低频 扎实"),
        ("F2", "职场决策需要理智与远见。", "职场 决策 需要 理智 与 远见"),
        ("F3", "今天天气真好，一起去公园野餐吧！", "今天 天气 真好 一起 去 公园 野餐 吧"),
    ]

    for spk, text, asr_text in persona_cases:
        p = phonemize(text)
        tokens = p.tokens
        words = asr_text.split()
        t_cur = 100
        timestamps = []
        for w in words:
            t_next = t_cur + len(w) * 150
            timestamps.append([t_cur, t_next])
            t_cur = t_next + 80

        total_ms = t_cur + 250
        total_samples = int(total_ms * sample_rate / 1000)
        audio = np.zeros(total_samples, dtype=np.float32)
        for ts in timestamps:
            s_idx = int(ts[0] * sample_rate / 1000)
            e_idx = int(ts[1] * sample_rate / 1000)
            audio[s_idx:e_idx] = np.sin(np.linspace(0, 50, e_idx - s_idx)).astype(np.float32) * 0.2

        total_frames = int(np.ceil(len(audio) / hop))

        class MockBackendModel:
            def __init__(self, raw_txt, ts):
                self.raw_txt = raw_txt
                self.ts = ts

            def generate(self, input):
                return [{"text": self.raw_txt, "timestamp": self.ts}]

        backend = ASRBackend("paraformer", MockBackendModel(asr_text, timestamps), "paraformer-zh")
        durations = align_audio_durations(
            audio=audio,
            sample_rate=sample_rate,
            hop=hop,
            tokens=tokens,
            text=text,
            asr_model=backend,
        )

        assert len(durations) == len(tokens), f"Duration length mismatch for {spk}"
        assert sum(durations) == total_frames, f"Frame conservation failed for {spk}"
        assert all(d >= 1 for d in durations), f"Duration floor violated for {spk}"
        qc = quality_probe(durations, tokens)
        assert qc.passed, f"QC failed for {spk}: {qc.reason}"


def test_quality_probe_rejection_criteria_and_alignment_conservation():
    tokens = ["<bos>", "b", "a", "p", "o", "m", "i", "<eos>"]

    # 1. Non-positive duration
    qc_non_pos = quality_probe([2, 2, 0, 2, 2, 2, 2, 2], tokens)
    assert not qc_non_pos.passed and "non_positive_duration" in qc_non_pos.reason

    # 2. Too many 1-frame durations
    qc_one_frame = quality_probe([2, 1, 1, 1, 1, 1, 1, 2], tokens, max_one_frame_ratio=0.1)
    assert not qc_one_frame.passed and "one_frame_fraction" in qc_one_frame.reason

    # 3. Excessive eos frames
    qc_eos_frames = quality_probe([2, 4, 4, 4, 4, 4, 4, 60], tokens, max_eos_frames=50)
    assert not qc_eos_frames.passed and "eos_frames" in qc_eos_frames.reason

    # 4. Excessive eos ratio
    qc_eos_ratio = quality_probe([2, 2, 2, 2, 2, 2, 2, 10], tokens, max_eos_ratio=0.20)
    assert not qc_eos_ratio.passed and "eos_ratio" in qc_eos_ratio.reason

    # 5. Voicing transition accuracy rejection when tot_trans >= 10
    voiced_tokens = ["<bos>", "b", "a", "p", "a", "d", "a", "t", "a", "g", "a", "k", "a", "<eos>"]
    durs_voiced = [2] * len(voiced_tokens)
    total_f = sum(durs_voiced)
    prosody_flat = np.ones((total_f, 3), dtype=np.float32)
    qc_voicing = quality_probe(durs_voiced, voiced_tokens, prosody=prosody_flat, min_voicing_flip_accuracy=0.5)
    assert not qc_voicing.passed and "voicing_flip_accuracy" in qc_voicing.reason

    # 6. Alignment token mismatch fast fallback conservation
    cfg = Config()
    mismatched_tokens = ["<bos>", "n", "i", "<eos>"]
    audio = np.zeros(40 * cfg.hop, dtype=np.float32)
    durs_fallback = align_audio_durations(audio, cfg.sample_rate, cfg.hop, mismatched_tokens, "你好，世界。")
    assert len(durs_fallback) == len(mismatched_tokens)
    assert sum(durs_fallback) == 40
    assert all(d >= 1 for d in durs_fallback)
def test_align_multi_clause_complex_punctuation_and_signal_conservation():
    cfg = Config()

    # 1. Short sentence with terminal punctuation
    text_short = "好的。"
    p_short = phonemize(text_short)
    audio_short = np.random.randn(25 * cfg.hop).astype(np.float32)
    durs_short = align_audio_durations(audio_short, cfg.sample_rate, cfg.hop, list(p_short.tokens), text_short)
    assert len(durs_short) == len(p_short.tokens)
    assert sum(durs_short) == 25
    assert all(d >= 1 for d in durs_short)
    qc_short = quality_probe(durs_short, list(p_short.tokens), max_one_frame_ratio=0.25)
    assert qc_short.passed is True

    # 2. Multi-clause sentence with mixed punctuation (comma, semicolon, period)
    text_multi = "第一部分完成，继续前行；胜利在望。"
    p_multi = phonemize(text_multi)
    total_frames = 120
    audio_multi = np.random.randn(total_frames * cfg.hop).astype(np.float32)
    durs_multi = align_audio_durations(audio_multi, cfg.sample_rate, cfg.hop, list(p_multi.tokens), text_multi)
    assert len(durs_multi) == len(p_multi.tokens)
    assert sum(durs_multi) == total_frames
    assert all(d >= 1 for d in durs_multi)
    qc_multi = quality_probe(durs_multi, list(p_multi.tokens))
    assert qc_multi.passed is True

    # 3. Leading and trailing silence allocation
    assert durs_multi[0] >= 1
    assert durs_multi[-1] >= 1


def test_align_chars_dp_edge_cases_and_quality_probe_properties():
    from tiny_voca_zh.align import _align_chars_dp, quality_probe

    # 1. Empty text chars returns empty list
    assert _align_chars_dp([], [{"char": "你", "start": 5, "end": 10}], lead_f=4, trail_f=4, total_frames=40) == []

    # 2. Empty ASR output falls back gracefully to uniform span
    res_no_asr = _align_chars_dp(["你", "好"], [], lead_f=4, trail_f=4, total_frames=40)
    assert len(res_no_asr) == 2
    assert res_no_asr[0]["char"] == "你" and res_no_asr[1]["char"] == "好"
    assert res_no_asr[0]["start"] == 4 and res_no_asr[1]["end"] == 36

    # 3. Completely disjoint characters & pinyin fall back to uniform span
    res_disjoint = _align_chars_dp(["你", "好"], [{"char": "狗", "start": 10, "end": 20}], lead_f=4, trail_f=4, total_frames=40)
    assert len(res_disjoint) == 2
    assert res_disjoint[0]["start"] == 4 and res_disjoint[1]["end"] == 36

    # 4. QualityProbe valid pass result properties
    tokens = ["<bos>", "n", "i", "h", "ao", "<eos>"]
    durs_ok = [4, 6, 8, 5, 9, 4]
    qc_ok = quality_probe(durs_ok, tokens)
    assert qc_ok.passed is True
    assert qc_ok.total_frames == sum(durs_ok)
    assert qc_ok.num_tokens == len(tokens)
    assert qc_ok.reason == "OK"

    # 5. Negative duration detection
    qc_neg = quality_probe([4, -1, 8, 5, 9, 4], tokens)
    assert qc_neg.passed is False
    assert "non_positive_duration" in qc_neg.reason

    # 6. High EOS ratio detection
    qc_eos = quality_probe([4, 6, 8, 5, 9, 40], tokens, max_eos_ratio=0.3)
    assert qc_eos.passed is False
    assert "eos_ratio" in qc_eos.reason
def test_align_audio_durations_onset_snapping_and_consonant_bounds():
    from tiny_voca_zh.align import align_audio_durations
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.text import phonemize

    cfg = Config()
    total_frames = 30
    audio = np.random.randn(total_frames * cfg.hop).astype(np.float32)

    # 1. Unvoiced consonant onset snapping: "他" (t, a) snaps to acoustic voicing onset
    text_unvoiced = "他。"
    p_unvoiced = phonemize(text_unvoiced)
    prosody_unvoiced = np.ones((total_frames, 3), dtype=np.float32)
    # Frames 2..6 are unvoiced (4 frames), then voiced from frame 6 onwards
    prosody_unvoiced[2:6, 1] = 0.0

    durs_unvoiced = align_audio_durations(
        audio, cfg.sample_rate, cfg.hop, list(p_unvoiced.tokens), text_unvoiced, prosody=prosody_unvoiced
    )
    assert len(durs_unvoiced) == len(p_unvoiced.tokens)
    assert sum(durs_unvoiced) == total_frames
    assert all(d >= 1 for d in durs_unvoiced)
    # Consonant 't' duration snapped to 4 frames
    t_idx = p_unvoiced.tokens.index("t")
    assert durs_unvoiced[t_idx] == 4

    # 2. Voiced consonant capping: "妈" (m, a) uses voiced path capped at max 6 frames
    text_voiced = "妈。"
    p_voiced = phonemize(text_voiced)
    prosody_voiced = np.ones((total_frames, 3), dtype=np.float32)

    durs_voiced = align_audio_durations(
        audio, cfg.sample_rate, cfg.hop, list(p_voiced.tokens), text_voiced, prosody=prosody_voiced
    )
    assert len(durs_voiced) == len(p_voiced.tokens)
    assert sum(durs_voiced) == total_frames
    assert all(d >= 1 for d in durs_voiced)
    m_idx = p_voiced.tokens.index("m")
    assert durs_voiced[m_idx] <= 6

def test_align_energy_valley_boundary_conditions_and_pinyin_base():
    from tiny_voca_zh.align import _char_pinyin_base, _compute_frame_energy, _find_energy_valley

    # 1. Valley with narrow range, empty matches, single-frame dropout, and genuine multi-frame pause
    energy = np.full(40, -2.0, dtype=np.float32)
    energy[8] = -8.0  # Spurious 1-frame dropout
    energy[20:25] = -9.0  # Genuine 5-frame silence valley

    assert _find_energy_valley(energy, lo=5, hi=6, anchor=5.5, threshold=-5.0) is None
    assert _find_energy_valley(energy, lo=0, hi=8, anchor=4.0, threshold=-5.0) is None
    assert _find_energy_valley(energy, lo=7, hi=10, anchor=8.0, threshold=-5.0) is None  # 1-frame dip ignored

    v_best = _find_energy_valley(energy, lo=0, hi=40, anchor=22.0, threshold=-5.0)
    assert v_best == (20, 25)

    # 2. _compute_frame_energy with insufficient prosody length fallback
    short_prosody = np.full((4, 3), -6.0, dtype=np.float32)
    audio = np.full(2400, 0.5, dtype=np.float32)
    # total_frames=10 > len(short_prosody)=4 -> falls back to audio RMS computation
    e_fallback = _compute_frame_energy(audio, hop=240, total_frames=10, prosody=short_prosody)
    assert len(e_fallback) == 10
    assert not np.allclose(e_fallback, -6.0)

    # Incompatible shape (1D prosody) fallback
    e_1d_fallback = _compute_frame_energy(audio, hop=240, total_frames=10, prosody=np.zeros(30, dtype=np.float32))
    assert len(e_1d_fallback) == 10

    # 3. _char_pinyin_base conversion and ASCII preservation
    assert _char_pinyin_base("好") == "hao"
    assert _char_pinyin_base("，") == "，"
    assert _char_pinyin_base(",") == ","
    assert _char_pinyin_base("A") == "a"
    assert _char_pinyin_base("9") == "9"


def test_ctc_viterbi_monotonicity_and_path_duration_conservation():
    import numpy as np
    import pytest
    from tiny_voca_zh.align import ctc_viterbi, path_to_durations, AlignmentSettings

    # 1. AlignmentSettings default invariants
    settings = AlignmentSettings()
    assert settings.onset_offset_seconds == -0.015
    assert settings.min_pause_frames == 4
    assert settings.energy_window == 512
    assert settings.min_consonant_frames == 2
    assert settings.min_vowel_frames == 3

    # 2. ctc_viterbi empty labels validation
    with pytest.raises(ValueError, match="no labels to align"):
        ctc_viterbi(np.zeros((10, 5)), labels=[])

    # 3. ctc_viterbi optimal path search and non-decreasing state monotonicity
    frames, vocab = 16, 6
    log_probs = np.full((frames, vocab), -20.0, dtype=np.float32)
    # Token 1 (id 2) active from frame 2..6, Token 2 (id 4) active from frame 8..14
    log_probs[0:2, 0] = 0.0    # Initial blank
    log_probs[2:7, 2] = 0.0    # Token 1
    log_probs[7:9, 0] = 0.0    # Middle blank
    log_probs[9:15, 4] = 0.0   # Token 2
    log_probs[15, 0] = 0.0     # Final blank

    path = ctc_viterbi(log_probs, labels=[2, 4], blank=0)
    assert len(path) == frames
    assert np.all(np.diff(path) >= 0), "CTC Viterbi path must be monotonically non-decreasing"
    assert path[0] == 0, "Path must begin at initial blank/label state"
    assert path[-1] in (3, 4), "Path must terminate at final label/blank state"

    # 4. path_to_durations conservation and bounds across expansion and compression
    # Exact target matches frames
    d_exact = path_to_durations(path, num_tokens=2, target_frames=16)
    assert len(d_exact) == 2
    assert sum(d_exact) == 16
    assert all(d >= 1 for d in d_exact)

    # Frame budget expansion (padding / slow speed)
    d_expand = path_to_durations(path, num_tokens=2, target_frames=30)
    assert len(d_expand) == 2
    assert sum(d_expand) == 30
    assert all(d >= 1 for d in d_expand)
    assert d_expand[0] > d_exact[0] and d_expand[1] > d_exact[1]

    # Frame budget compression (fast speed)
    d_compress = path_to_durations(path, num_tokens=2, target_frames=6)
    assert len(d_compress) == 2
    assert sum(d_compress) == 6
    assert all(d >= 1 for d in d_compress)
    assert d_compress[0] < d_exact[0] and d_compress[1] < d_exact[1]
