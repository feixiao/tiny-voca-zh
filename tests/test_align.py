import numpy as np
import pytest
import torch

from tiny_voca_zh.align import (
    AlignmentSettings,
    _align_chars_dp,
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
