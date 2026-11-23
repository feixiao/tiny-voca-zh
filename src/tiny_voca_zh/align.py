"""Mandarin Chinese phoneme-level forced alignment for tiny-voca-zh.

Uses prompt-free ASR character timestamps (Paraformer-zh preferred) with
pinyin-aware DP anchoring and acoustic energy-valley snapping for pauses.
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


def _char_pinyin_base(ch: str) -> str:
    """Return toneless base pinyin for similarity matching in DP."""
    py = pinyin(ch, style=Style.NORMAL, errors="ignore")
    if py and py[0] and py[0][0]:
        return py[0][0].lower()
    return ch.lower()


def _align_chars_dp(
    text_chars: list[str],
    whisper_chars: list[dict],
    lead_f: int,
    trail_f: int,
    total_frames: int
) -> list[dict]:
    """Align text characters to ASR character timestamps using pinyin-aware LCS DP."""
    n, m = len(text_chars), len(whisper_chars)
    if n == 0:
        return []

    speech_end = max(lead_f + n * 2, total_frames - trail_f)

    def _uniform_span(lo: int, hi: int, count: int) -> list[list[int]]:
        span = max(count * 2, hi - lo)
        step = span // count
        cur = lo
        out = []
        for k in range(count):
            nxt = cur + step if k < count - 1 else max(cur + 2, hi)
            out.append([cur, max(cur + 2, nxt)])
            cur = out[-1][1]
        return out

    if m == 0:
        bounds = _uniform_span(lead_f, speech_end, n)
        return [{"char": text_chars[idx], "start": bounds[idx][0], "end": bounds[idx][1]} for idx in range(n)]

    text_py = [_char_pinyin_base(c) for c in text_chars]
    asr_py = [_char_pinyin_base(w["char"]) for w in whisper_chars]

    def _match_score(i: int, j: int) -> int:
        if text_chars[i] == whisper_chars[j]["char"]:
            return 3
        if text_py[i] == asr_py[j]:
            return 2
        return 0

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            score = _match_score(i - 1, j - 1)
            if score > 0:
                dp[i][j] = max(dp[i - 1][j - 1] + score, dp[i - 1][j], dp[i][j - 1])
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    i, j = n, m
    matched: dict[int, int] = {}
    while i > 0 and j > 0:
        score = _match_score(i - 1, j - 1)
        if score > 0 and dp[i][j] == dp[i - 1][j - 1] + score:
            matched[i - 1] = j - 1
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1

    if not matched:
        bounds = _uniform_span(lead_f, speech_end, n)
        return [{"char": text_chars[idx], "start": bounds[idx][0], "end": bounds[idx][1]} for idx in range(n)]

    all_bounds: list[Optional[list[int]]] = [None] * n
    for text_idx, asr_idx in matched.items():
        s = int(whisper_chars[asr_idx]["start"])
        e = max(s + 2, int(whisper_chars[asr_idx]["end"]))
        all_bounds[text_idx] = [s, e]

    first_matched = min(matched.keys())
    if first_matched > 0:
        fill = _uniform_span(lead_f, max(lead_f + first_matched * 2, all_bounds[first_matched][0]), first_matched)
        for idx in range(first_matched):
            all_bounds[idx] = fill[idx]

    last_matched = max(matched.keys())
    trail_unmatched = n - 1 - last_matched
    if trail_unmatched > 0:
        last_end = all_bounds[last_matched][1]
        fill = _uniform_span(last_end, max(last_end + trail_unmatched * 2, speech_end), trail_unmatched)
        for offset, idx in enumerate(range(last_matched + 1, n)):
            all_bounds[idx] = fill[offset]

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
            gap_count = next_idx - prev_idx - 1
            fill = _uniform_span(prev_end, max(prev_end + gap_count * 2, next_start), gap_count)
            for k in range(gap_count):
                all_bounds[prev_idx + 1 + k] = fill[k]

    return [{"char": text_chars[idx], "start": all_bounds[idx][0], "end": all_bounds[idx][1]} for idx in range(n)]


def _compute_frame_energy(audio: np.ndarray, hop: int, total_frames: int, prosody: Optional[np.ndarray]) -> np.ndarray:
    if prosody is not None and prosody.ndim == 2 and prosody.shape[1] >= 3 and len(prosody) >= total_frames:
        return prosody[:total_frames, 2].astype(np.float32)
    padded = np.pad(audio.astype(np.float32), (0, max(0, total_frames * hop - len(audio))))
    frames_view = padded[: total_frames * hop].reshape(total_frames, hop)
    rms = np.sqrt(np.mean(frames_view ** 2, axis=1))
    return np.log(np.maximum(rms, 1e-5)).astype(np.float32)


def _find_energy_valley(
    energy: np.ndarray,
    lo: int,
    hi: int,
    anchor: float,
    threshold: float,
) -> Optional[tuple[int, int]]:
    """Find the best contiguous low-energy run (<= threshold) inside [lo, hi)."""
    if hi - lo < 2:
        return None
    runs: list[tuple[int, int]] = []
    cur_start: Optional[int] = None
    for f in range(lo, hi):
        if energy[f] <= threshold:
            if cur_start is None:
                cur_start = f
        else:
            if cur_start is not None:
                if f - cur_start >= 2:
                    runs.append((cur_start, f))
                cur_start = None
    if cur_start is not None and hi - cur_start >= 2:
        runs.append((cur_start, hi))
    if not runs:
        return None
    # Prefer runs close to the ASR gap anchor and wide enough to represent a true pause
    return min(runs, key=lambda r: (abs(0.5 * (r[0] + r[1]) - anchor) - 0.5 * (r[1] - r[0])))


def _extract_asr_chars(
    asr_model,
    audio: np.ndarray,
    sample_rate: int,
    hop: int,
) -> list[dict]:
    """Extract character-level frame intervals from ASRBackend or WhisperModel without initial_prompt."""
    if asr_model is None:
        return []
    asr_chars: list[dict] = []
    try:
        from .asr import ASRBackend, transcribe_asr

        if isinstance(asr_model, ASRBackend):
            res = transcribe_asr(asr_model, audio, sample_rate=sample_rate, with_timestamps=True)
            for tok in res.tokens:
                sf = max(0, int(round(tok.start_sec * sample_rate / hop)))
                ef = max(sf + len(tok.text), int(round(tok.end_sec * sample_rate / hop)))
                if len(tok.text) == 1:
                    asr_chars.append({"char": tok.text, "start": sf, "end": ef})
                else:
                    step = (ef - sf) // len(tok.text)
                    cur = sf
                    for idx, ch in enumerate(tok.text):
                        nxt = cur + step if idx < len(tok.text) - 1 else ef
                        asr_chars.append({"char": ch, "start": cur, "end": max(cur + 1, nxt)})
                        cur = nxt
            return asr_chars

        # Legacy Faster-Whisper model fallback (strictly no initial_prompt)
        import scipy.signal

        if sample_rate != 16000:
            audio_16k = scipy.signal.resample(audio, int(len(audio) * 16000 / sample_rate)).astype(np.float32)
        else:
            audio_16k = audio.astype(np.float32)
        segments, _ = asr_model.transcribe(audio_16k, language="zh", word_timestamps=True)
        for seg in segments:
            for w in getattr(seg, "words", None) or []:
                clean = re.sub(r"[^\w\u4e00-\u9fff]", "", zhconv.convert(w.word, "zh-cn"))
                if not clean or (w.end - w.start) < 0.01:
                    continue
                sf = max(0, int(round(w.start * sample_rate / hop)))
                ef = max(sf + len(clean), int(round(w.end * sample_rate / hop)))
                step = (ef - sf) // len(clean)
                cur = sf
                for idx, ch in enumerate(clean):
                    nxt = cur + step if idx < len(clean) - 1 else ef
                    asr_chars.append({"char": ch, "start": cur, "end": max(cur + 1, nxt)})
                    cur = nxt
    except Exception:
        return []
    return asr_chars


def align_audio_durations(
    audio: np.ndarray,
    sample_rate: int,
    hop: int,
    tokens: list[str],
    text: str,
    asr_model=None,
    prosody: Optional[np.ndarray] = None
) -> list[int]:
    """Compute millisecond-accurate, signal-snapped frame durations without prompt leakage."""
    total_frames = math.ceil(len(audio) / hop)
    norm = normalize_text(text)

    # 1. Parse text into characters and token mapping
    words_cut = jieba.lcut(norm, cut_all=False)
    char_entries: list[tuple[str, bool, list[str]]] = []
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

    # 2. Frame energy & initial lead/trail silence detection
    frame_energy = _compute_frame_energy(audio, hop, total_frames, prosody)
    p30_energy = float(np.percentile(frame_energy, 30))
    p95_energy = float(np.percentile(frame_energy, 95))
    # Use energy-range adaptive silence floor (<= p30) so dense utterances don't clip soft trailing speech
    valley_thr = min(p30_energy, p95_energy - 2.4)

    active_idx = np.where(frame_energy > valley_thr)[0]
    lead_silence = int(active_idx[0]) if len(active_idx) else 4
    trail_silence = int(total_frames - active_idx[-1] - 1) if len(active_idx) else 4
    lead_silence = max(2, min(lead_silence, max(2, total_frames // 6)))
    trail_silence = max(2, min(trail_silence, max(2, total_frames // 6)))

    # 3. Extract prompt-free ASR character timestamps and align via pinyin-aware DP
    asr_chars = _extract_asr_chars(asr_model, audio, sample_rate, hop)
    text_chars = [ch for ch, is_p, _ in char_entries if not is_p]
    aligned_intervals = _align_chars_dp(text_chars, asr_chars, lead_silence, trail_silence, total_frames)

    # Refine lead_silence with first ASR onset if leading frames are quiet
    if aligned_intervals and asr_chars:
        first_s = aligned_intervals[0]["start"]
        if first_s > lead_silence and np.all(frame_energy[lead_silence:first_s] <= valley_thr):
            lead_silence = min(max(2, total_frames // 6), first_s)

    # Minimum frames needed per entry for safe forward planning
    def _min_entry_frames(is_p: bool, toks: list[str]) -> int:
        if is_p:
            return 1
        return max(2, len(toks) * 2)

    min_after = [0] * (len(char_entries) + 1)
    for idx in range(len(char_entries) - 1, -1, -1):
        _, is_p, toks = char_entries[idx]
        min_after[idx] = min_after[idx + 1] + _min_entry_frames(is_p, toks)

    # Separate trailing punctuation (after last spoken character) to share trailing quiet region
    last_char_entry = max((idx for idx, (_, is_p, _) in enumerate(char_entries) if not is_p), default=-1)
    trailing_punct_count = max(0, len(char_entries) - 1 - last_char_entry)

    speech_end = total_frames - trail_silence
    eos_min = 2 if trail_silence >= 4 else 1
    if trailing_punct_count > 0:
        if trail_silence >= trailing_punct_count + eos_min:
            # Share trailing quiet region: final punct takes first part, <eos> takes remainder
            final_punct_total = max(trailing_punct_count, trail_silence // 2)
            final_punct_total = min(final_punct_total, trail_silence - eos_min)
            speech_end = total_frames - trail_silence
        else:
            final_punct_total = trailing_punct_count
            speech_end = total_frames - final_punct_total - eos_min
    else:
        final_punct_total = 0

    # 4. Pre-resolve character and internal-pause intervals with acoustic valley snapping
    # Group entries into spoken chars + punctuation gaps
    entry_spans: list[tuple[int, int]] = [(0, 0)] * len(char_entries)
    cur_frame = lead_silence
    char_idx = 0
    num_text_chars = len(aligned_intervals)

    # Map char_entries index -> char_idx
    entry_to_char: dict[int, int] = {}
    c_ptr = 0
    for idx, (_, is_p, _) in enumerate(char_entries):
        if not is_p:
            entry_to_char[idx] = c_ptr
            c_ptr += 1

    idx = 0
    while idx < len(char_entries):
        _, is_punct, toks = char_entries[idx]
        if idx > last_char_entry:
            # Trailing punctuation after last spoken character -> allocate inside trailing quiet region
            rem_punct = len(char_entries) - idx
            base_p = final_punct_total // rem_punct
            extra_p = final_punct_total % rem_punct
            for offset in range(rem_punct):
                dur = max(1, base_p + (1 if offset < extra_p else 0))
                entry_spans[idx + offset] = (cur_frame, cur_frame + dur)
                cur_frame += dur
            break

        if is_punct:
            # Leading or consecutive punctuation before first spoken char
            max_end = speech_end - min_after[idx + 1]
            dur = max(1, min(2, max_end - cur_frame))
            entry_spans[idx] = (cur_frame, cur_frame + dur)
            cur_frame += dur
            idx += 1
            continue

        # Spoken character entry
        c_idx = entry_to_char[idx]
        cb = aligned_intervals[c_idx]
        min_c_frames = _min_entry_frames(False, toks)
        max_c_end = speech_end - min_after[idx + 1]
        start_f = cur_frame

        # Check if followed by internal punctuation run before next spoken char
        next_idx = idx + 1
        punct_run_end = next_idx
        while punct_run_end <= last_char_entry and char_entries[punct_run_end][1]:
            punct_run_end += 1

        if punct_run_end > next_idx and c_idx + 1 < num_text_chars:
            # Character followed by internal punctuation(s) then next_char
            n_punct = punct_run_end - next_idx
            next_cb = aligned_intervals[c_idx + 1]
            next_min = _min_entry_frames(False, char_entries[punct_run_end][2])
            max_punct_end = speech_end - min_after[punct_run_end]

            search_lo = max(start_f + min_c_frames, min(cb["end"] - 10, next_cb["start"] - 10))
            search_hi = min(max_punct_end, max(cb["end"] + 12, next_cb["start"] + 12))
            anchor = 0.5 * (cb["end"] + next_cb["start"])
            valley = _find_energy_valley(frame_energy, search_lo, search_hi, anchor, valley_thr)

            if valley is not None:
                v_start, v_end = valley
                # Match true acoustic pause valleys during training (inference clamps max_punct_frames separately)
                max_pause = max(n_punct, min(120, total_frames // 3))
                if v_end - v_start > max_pause:
                    v_end = v_start + max_pause
                char_end = max(start_f + min_c_frames, min(v_start, max_c_end))
                p_total = max(n_punct, min(v_end - char_end, max_punct_end - char_end))
            else:
                # No acoustic pause: place short 2-frame punctuation at local energy minimum
                p_total = min(n_punct * 2, max(n_punct, max_punct_end - (start_f + min_c_frames)))
                lo_m = max(start_f + min_c_frames, min(cb["end"] - 4, max_punct_end - p_total))
                hi_m = min(max_punct_end - p_total, max(lo_m + 1, next_cb["start"] + 4))
                if hi_m > lo_m:
                    char_end = lo_m + int(np.argmin(frame_energy[lo_m:hi_m]))
                else:
                    char_end = max(start_f + min_c_frames, min(cb["end"], max_punct_end - p_total))

            entry_spans[idx] = (start_f, char_end)
            p_cur = char_end
            base_p, rem_p = p_total // n_punct, p_total % n_punct
            for offset in range(n_punct):
                pd = max(1, base_p + (1 if offset < rem_p else 0))
                entry_spans[next_idx + offset] = (p_cur, p_cur + pd)
                p_cur += pd
            cur_frame = p_cur
            idx = punct_run_end
            continue

        if c_idx + 1 < num_text_chars:
            next_cb = aligned_intervals[c_idx + 1]
            gap = next_cb["start"] - cb["end"]
            if gap > 10:
                # Unpunctuated mid-sentence pause: split around valley midpoint so neither vowel overflows
                valley = _find_energy_valley(
                    frame_energy,
                    max(start_f + min_c_frames, cb["end"] - 4),
                    min(max_c_end, next_cb["start"] + 4),
                    0.5 * (cb["end"] + next_cb["start"]),
                    valley_thr,
                )
                target_end = int(round(0.5 * (valley[0] + valley[1]))) if valley else (cb["end"] + gap // 2)
            elif gap > 0:
                # Small gap: snap to energy minimum or ASR end
                lo_g = max(start_f + min_c_frames, cb["end"] - 1)
                hi_g = min(max_c_end, next_cb["start"] + 1)
                target_end = lo_g + int(np.argmin(frame_energy[lo_g:hi_g])) if hi_g > lo_g else cb["end"]
            else:
                target_end = cb["end"]
            char_end = max(start_f + min_c_frames, min(target_end, max_c_end))
        else:
            # Last spoken character extends to speech_end
            char_end = max(start_f + min_c_frames, speech_end)

        entry_spans[idx] = (start_f, char_end)
        cur_frame = char_end
        idx += 1

    # 5. Convert entry spans into phoneme durations
    durations = [lead_silence]
    voiced_flag = prosody[:, 1] if (prosody is not None and prosody.ndim == 2 and prosody.shape[1] >= 2) else None

    for idx, (_, is_punct, toks) in enumerate(char_entries):
        start_f, end_f = entry_spans[idx]
        span = max(1 if is_punct else len(toks) * 2, end_f - start_f)
        if is_punct or len(toks) == 1:
            durations.append(span)
        else:
            c_tok, _ = toks[0], toks[1]
            if c_tok in UNVOICED_CONSONANTS:
                max_c = min(7, max(2, int(span * 0.35)))
                c_dur = max(2, min(int(span * 0.28), max_c))
                if voiced_flag is not None and end_f > start_f:
                    vf_slice = voiced_flag[start_f:end_f]
                    onsets = np.where(vf_slice > 0.5)[0]
                    if len(onsets) > 0 and onsets[0] >= 2 and (span - onsets[0]) >= 4:
                        c_dur = max(2, min(int(onsets[0]), max_c))
                v_dur = max(2, span - c_dur)
            else:
                max_c = min(6, max(2, int(span * 0.30)))
                c_dur = max(2, min(int(span * 0.25), max_c))
                v_dur = max(2, span - c_dur)
            durations.extend([c_dur, v_dur])

    eos_dur = max(1, total_frames - sum(durations))
    durations.append(eos_dur)

    diff = total_frames - sum(durations)
    vowel_indices = [
        i for i, t in enumerate(tokens)
        if t in VOICED_PHONES and i > 0 and i < len(tokens) - 1
    ]
    alloc_pool = vowel_indices if vowel_indices else list(range(1, len(durations) - 1))
    p_idx = 0
    while diff != 0:
        i_tok = alloc_pool[p_idx % len(alloc_pool)]
        if diff > 0:
            durations[i_tok] += 1
            diff -= 1
        elif durations[i_tok] > 4:
            durations[i_tok] -= 1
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
    max_eos_frames: int = 50,
    max_consonant_frames: Optional[int] = None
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
    if max_consonant_frames is not None:
        for tok, dur in zip(tokens, durations):
            if tok in UNVOICED_CONSONANTS and dur > max_consonant_frames:
                reasons.append(f"consonant_frames ({tok}={dur}) > {max_consonant_frames}")
                break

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
