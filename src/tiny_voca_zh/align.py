"""Mandarin Chinese phoneme-level forced alignment for tiny-voca-zh.

Uses Whisper word timestamps with sequence-aligned character anchoring,
VAD silence segmentation, and CTC Viterbi alignment for phoneme duration modeling.
"""

from dataclasses import dataclass
import math
import re
from typing import Optional

import jieba
import numpy as np
from pypinyin import Style, pinyin
import torch
import zhconv

from .g2p import split_pinyin
from .text import (
    BOS,
    CONSONANTS,
    EOS,
    PHONE_SET,
    PUNCTUATION,
    SP,
    UNK,
    VOWELS,
)
from .tn import normalize_text


VOICED_PHONES = set(VOWELS) | {"m", "n", "l", "r", "y", "w"}
UNVOICED_CONSONANTS = set(CONSONANTS) - {"m", "n", "l", "r", "y", "w"}


@dataclass(frozen=True)
class AlignmentSettings:
    onset_offset_seconds: float = -0.015  # 15 ms onset lead
    min_pause_frames: int = 4             # ~42 ms pause threshold
    energy_window: int = 512
    min_consonant_frames: int = 2
    min_vowel_frames: int = 3


@dataclass
class QualityProbeResult:
    passed: bool
    one_frame_fraction: float
    voicing_flip_accuracy: float
    eos_ratio: float
    total_frames: int
    num_tokens: int
    reason: str = ""


def ctc_viterbi(log_probs: np.ndarray, labels: list[int], blank: int = 0) -> np.ndarray:
    """Best CTC path via Viterbi dynamic programming.
    log_probs: [T, vocab]
    labels: [N]
    Returns per-frame state indices (state 2k+1 corresponds to token k).
    """
    frames, count = log_probs.shape[0], len(labels)
    if count < 1:
        raise ValueError("no labels to align")
    states = 2 * count + 1
    extended = np.full(states, blank, dtype=np.int64)
    extended[1::2] = labels

    skip = np.zeros(states, dtype=bool)
    skip[3::2] = extended[3::2] != extended[1:-2:2]

    score = np.full(states, -np.inf)
    score[0] = log_probs[0, blank]
    score[1] = log_probs[0, extended[1]]

    back = np.zeros((frames, states), dtype=np.int16)

    for t in range(1, frames):
        prev = score.copy()
        one = np.concatenate(([-np.inf], prev[:-1]))
        two = np.concatenate(([-np.inf, -np.inf], np.where(skip[2:], prev[:-2], -np.inf)))

        stay_better = prev >= one
        best_prev = np.where(stay_better, prev, one)
        back[t] = np.where(stay_better, 0, 1)

        skip_better = two > best_prev
        best_prev = np.where(skip_better, two, best_prev)
        back[t] = np.where(skip_better, 2, back[t])

        score = best_prev + log_probs[t, extended]

    # Backtracking
    path = np.zeros(frames, dtype=np.int64)
    path[-1] = (states - 1) if score[-1] >= score[-2] else (states - 2)

    for t in range(frames - 1, 0, -1):
        delta = back[t, path[t]]
        path[t - 1] = path[t] - delta

    return path


def path_to_durations(path: np.ndarray, num_tokens: int, target_frames: int) -> list[int]:
    """Convert CTC state path into per-token integer frame durations."""
    token_frames = [0] * num_tokens
    for s in path:
        if s % 2 == 1:
            tok_idx = (s - 1) // 2
            if 0 <= tok_idx < num_tokens:
                token_frames[tok_idx] += 1

    durations = [max(1, f) for f in token_frames]
    curr_sum = sum(durations)
    diff = target_frames - curr_sum

    idx = 0
    step = 1 if diff > 0 else -1
    while diff != 0:
        if step > 0 or durations[idx] > 1:
            durations[idx] += step
            diff -= step
        idx = (idx + 1) % num_tokens

    assert sum(durations) == target_frames
    return durations


def _align_chars_dp(
    text_chars: list[str],
    whisper_chars: list[dict],
    lead_f: int,
    trail_f: int,
    total_frames: int
) -> list[dict]:
    """Align text characters to Whisper recognized characters using LCS dynamic programming."""
    n, m = len(text_chars), len(whisper_chars)
    if n == 0:
        return []

    if m == 0:
        # Fall back to uniform speech segment partition
        speech_span = max(n * 4, total_frames - lead_f - trail_f)
        step = speech_span // n
        cur = lead_f
        intervals = []
        for idx in range(n):
            nxt = cur + step if idx < n - 1 else total_frames - trail_f
            intervals.append({"char": text_chars[idx], "start": cur, "end": max(cur + 2, nxt)})
            cur = nxt
        return intervals

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if text_chars[i - 1] == whisper_chars[j - 1]["char"]:
                dp[i][j] = dp[i - 1][j - 1] + 2
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    i, j = n, m
    matched = {}
    while i > 0 and j > 0:
        if text_chars[i - 1] == whisper_chars[j - 1]["char"] and dp[i][j] == dp[i - 1][j - 1] + 2:
            matched[i - 1] = j - 1
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1

    all_bounds = [None] * n
    for text_idx, wh_idx in matched.items():
        all_bounds[text_idx] = [whisper_chars[wh_idx]["start"], whisper_chars[wh_idx]["end"]]

    if not matched:
        speech_span = max(n * 4, total_frames - lead_f - trail_f)
        step = speech_span // n
        cur = lead_f
        intervals = []
        for idx in range(n):
            nxt = cur + step if idx < n - 1 else total_frames - trail_f
            intervals.append({"char": text_chars[idx], "start": cur, "end": max(cur + 2, nxt)})
            cur = nxt
        return intervals

    first_matched = min(matched.keys())
    first_start = all_bounds[first_matched][0]
    if first_matched > 0:
        span = max(first_matched * 4, first_start - lead_f)
        step = span // first_matched
        cur = lead_f
        for idx in range(first_matched):
            nxt = cur + step if idx < first_matched - 1 else first_start
            all_bounds[idx] = [cur, nxt]
            cur = nxt

    last_matched = max(matched.keys())
    last_end = all_bounds[last_matched][1]
    trail_unmatched = n - 1 - last_matched
    if trail_unmatched > 0:
        span = max(trail_unmatched * 4, (total_frames - trail_f) - last_end)
        step = span // trail_unmatched
        cur = last_end
        for idx in range(last_matched + 1, n):
            nxt = cur + step if idx < n - 1 else (total_frames - trail_f)
            all_bounds[idx] = [cur, nxt]
            cur = nxt

    for idx in range(n):
        if all_bounds[idx] is None:
            prev_idx = idx - 1
            while all_bounds[prev_idx] is None:
                prev_idx -= 1
            next_idx = idx + 1
            while all_bounds[next_idx] is None:
                next_idx += 1
            prev_end = all_bounds[prev_idx][1]
            next_start = all_bounds[next_idx][0]
            gap_len = next_idx - prev_idx
            k = idx - prev_idx
            dur = max(gap_len * 4, next_start - prev_end)
            step = dur // gap_len
            cur = prev_end + (k - 1) * step
            nxt = prev_end + k * step if idx < next_idx - 1 else next_start
            all_bounds[idx] = [cur, nxt]

    return [{"char": text_chars[idx], "start": all_bounds[idx][0], "end": all_bounds[idx][1]} for idx in range(n)]


def align_audio_durations(
    audio: np.ndarray,
    sample_rate: int,
    hop: int,
    tokens: list[str],
    text: str,
    asr_model=None,
    prosody: Optional[np.ndarray] = None
) -> list[int]:
    """Compute millisecond-accurate, character-anchored frame durations using Whisper with sequence alignment."""
    total_frames = math.ceil(len(audio) / hop)
    norm = normalize_text(text)

    # 1. Parse text into characters and token mapping
    words_cut = jieba.lcut(norm, cut_all=False)
    char_entries = []
    for word in words_cut:
        if re.fullmatch(r"[\s,\.\?!;:\"'\(\)—…，。？！；：、]+", word):
            for ch in word:
                if not ch.isspace():
                    char_entries.append((ch, True, [ch]))
            continue
        py_list = pinyin(word, style=Style.TONE3, neutral_tone_with_five=True)
        for char, py_entry in zip(word, py_list):
            py_str = py_entry[0] if py_entry else ""
            init, fin, _ = split_pinyin(py_str)
            toks = []
            if init:
                toks.append(init)
            if fin:
                toks.append(fin)
            char_entries.append((char, False, toks))

    all_toks = [BOS]
    for _, _, toks in char_entries:
        all_toks.extend(toks)
    all_toks.append(EOS)

    # Fast fallback if token counts mismatch
    if len(all_toks) != len(tokens):
        durations = [max(1, total_frames // len(tokens))] * len(tokens)
        durations[-1] += total_frames - sum(durations)
        return durations

    # 2. VAD: determine lead and trail silence
    rms = np.array([
        np.sqrt(np.mean(audio[f * hop : (f + 1) * hop] ** 2))
        if (f + 1) * hop <= len(audio) else 0.0
        for f in range(total_frames)
    ])
    voiced_idx = np.where(rms > 0.003)[0]
    lead_silence = int(voiced_idx[0]) if len(voiced_idx) else 4
    trail_silence = int(total_frames - voiced_idx[-1] - 1) if len(voiced_idx) else 4
    lead_silence = max(2, min(lead_silence, total_frames // 6))
    trail_silence = max(2, min(trail_silence, total_frames // 6))

    # 3. Transcribe audio with Whisper using normalized prompt for character timestamps
    valid_words = []
    if asr_model is not None:
        try:
            import scipy.signal
            if sample_rate != 16000:
                audio_16k = scipy.signal.resample(audio, int(len(audio) * 16000 / sample_rate)).astype(np.float32)
            else:
                audio_16k = audio.astype(np.float32)

            segments, _ = asr_model.transcribe(
                audio_16k,
                language="zh",
                word_timestamps=True,
                initial_prompt=norm
            )
            raw_words = [w for s in segments for w in s.words if w.word.strip()]
            for w in raw_words:
                clean = re.sub(r"[^\w\u4e00-\u9fff]", "", zhconv.convert(w.word, "zh-cn"))
                if not clean or (w.end - w.start) < 0.01:
                    continue
                valid_words.append({
                    "word": clean,
                    "start_frame": int(w.start * sample_rate / hop),
                    "end_frame": int(w.end * sample_rate / hop)
                })
        except Exception:
            valid_words = []

    whisper_chars = []
    for w in valid_words:
        clean = w["word"]
        dur = max(len(clean), w["end_frame"] - w["start_frame"])
        step = dur // len(clean)
        cur = w["start_frame"]
        for idx, c in enumerate(clean):
            nxt = cur + step if idx < len(clean) - 1 else w["end_frame"]
            whisper_chars.append({"char": c, "start": cur, "end": nxt})
            cur = nxt

    text_chars = [ch for ch, is_p, _ in char_entries if not is_p]
    aligned_intervals = _align_chars_dp(text_chars, whisper_chars, lead_silence, trail_silence, total_frames)

    # 4. Assemble durations token by token
    durations = [lead_silence]
    char_idx = 0
    last_end_frame = lead_silence
    num_text_chars = len(aligned_intervals)

    voiced_flag = prosody[:, 1] if (prosody is not None and prosody.ndim == 2 and prosody.shape[1] >= 2) else None

    for entry_idx, (_, is_punct, toks) in enumerate(char_entries):
        if is_punct:
            if char_idx < num_text_chars:
                next_start = aligned_intervals[char_idx]["start"]
                gap = max(4, min(24, next_start - last_end_frame))
            else:
                gap = 6
            durations.append(gap)
            last_end_frame += gap
        else:
            cb = aligned_intervals[char_idx]
            start_f = last_end_frame
            # Look ahead: if next entry is punctuation, end at cb["end"]; otherwise extend contiguously
            has_punct_after = (entry_idx + 1 < len(char_entries)) and char_entries[entry_idx + 1][1]
            if has_punct_after:
                end_f = max(start_f + len(toks) * 2, cb["end"])
            elif char_idx + 1 < num_text_chars:
                next_cb = aligned_intervals[char_idx + 1]
                end_f = max(start_f + len(toks) * 2, min(cb["end"], next_cb["start"]))
            else:
                end_f = max(start_f + len(toks) * 2, total_frames - trail_silence)

            span = max(len(toks) * 2, end_f - start_f)
            last_end_frame = start_f + span
            char_idx += 1

            if len(toks) == 1:
                durations.append(span)
            else:
                c_tok, _ = toks[0], toks[1]
                if c_tok in UNVOICED_CONSONANTS:
                    max_c = min(7, max(2, int(span * 0.35)))
                    c_dur = max(2, min(int(span * 0.28), max_c))
                    if voiced_flag is not None:
                        vf_slice = voiced_flag[start_f:last_end_frame]
                        onsets = np.where(vf_slice > 0.5)[0]
                        if len(onsets) > 0 and onsets[0] >= 2 and (span - onsets[0]) >= 4:
                            c_dur = max(2, min(int(onsets[0]), max_c))
                    v_dur = max(4, span - c_dur)
                else:
                    max_c = min(6, max(2, int(span * 0.30)))
                    c_dur = max(2, min(int(span * 0.25), max_c))
                    v_dur = max(4, span - c_dur)
                durations.extend([c_dur, v_dur])

    eos_dur = max(4, total_frames - sum(durations))
    durations.append(eos_dur)

    diff = total_frames - sum(durations)
    # Prefer adjusting longer durations (vowels/pauses) rather than short consonants
    vowel_indices = [
        i for i, t in enumerate(tokens)
        if t in VOICED_PHONES and i > 0 and i < len(tokens) - 1
    ]
    alloc_pool = vowel_indices if vowel_indices else list(range(1, len(durations) - 1))
    p_idx = 0
    while diff != 0:
        idx = alloc_pool[p_idx % len(alloc_pool)]
        if diff > 0:
            durations[idx] += 1
            diff -= 1
        elif durations[idx] > 4:
            durations[idx] -= 1
            diff += 1
        p_idx += 1
        if p_idx > len(alloc_pool) * 20:
            durations[-1] += diff
            break
    assert len(durations) == len(tokens), f"duration count mismatch: {len(durations)} vs {len(tokens)}"
    assert sum(durations) == total_frames, f"duration sum mismatch: {sum(durations)} vs {total_frames}"
    return durations


def quality_probe(
    durations: list[int],
    tokens: list[str],
    prosody: Optional[np.ndarray] = None,
    max_one_frame_ratio: float = 0.05,
    min_voicing_flip_accuracy: float = 0.10,
    max_eos_ratio: float = 0.15,
    max_eos_frames: int = 50
) -> QualityProbeResult:
    """Run Quality Control (QC) Probe on alignment durations against acoustic features."""
    total_frames = sum(durations)
    n_tokens = len(tokens)
    eos_ratio = durations[-1] / max(1, total_frames)

    internal_durations = durations[1:-1]
    one_frame_count = sum(d == 1 for d in internal_durations)
    one_frame_fraction = one_frame_count / max(1, len(internal_durations))

    # Voicing transition matching
    tot_trans = 0
    mat_trans = 0
    if prosody is not None and prosody.ndim == 2 and prosody.shape[1] >= 2:
        voiced_flag = prosody[:, 1]
        cur_f = durations[0]
        for idx in range(1, n_tokens - 1):
            pt, ct = tokens[idx - 1], tokens[idx]
            dur = durations[idx]
            if (pt in VOICED_PHONES) != (ct in VOICED_PHONES):
                tot_trans += 1
                window = voiced_flag[max(0, cur_f - 3): min(len(voiced_flag), cur_f + 4)]
                if len(window) > 1 and np.any(np.diff(window > 0.5) != 0):
                    mat_trans += 1
            cur_f += dur

    voicing_flip_accuracy = (mat_trans / tot_trans) if tot_trans > 0 else 1.0

    reasons = []
    if any(d < 1 for d in durations):
        reasons.append(f"non_positive_duration (min={min(durations)})")
    if one_frame_fraction > max_one_frame_ratio:
        reasons.append(f"one_frame_fraction ({one_frame_fraction:.3f}) > {max_one_frame_ratio}")
    if eos_ratio > max_eos_ratio:
        reasons.append(f"eos_ratio ({eos_ratio:.3f}) > {max_eos_ratio}")
    if durations[-1] > max_eos_frames:
        reasons.append(f"eos_frames ({durations[-1]}) > {max_eos_frames}")
    if tot_trans >= 10 and min_voicing_flip_accuracy > 0 and voicing_flip_accuracy < min_voicing_flip_accuracy:
        reasons.append(f"voicing_flip_accuracy ({voicing_flip_accuracy:.3f}) < {min_voicing_flip_accuracy}")

    passed = len(reasons) == 0
    return QualityProbeResult(
        passed=passed,
        one_frame_fraction=one_frame_fraction,
        voicing_flip_accuracy=voicing_flip_accuracy,
        eos_ratio=eos_ratio,
        total_frames=total_frames,
        num_tokens=n_tokens,
        reason="; ".join(reasons) if reasons else "OK"
    )
