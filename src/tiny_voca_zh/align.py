"""Mandarin Chinese phoneme-level forced alignment for tiny-voca-zh.

Uses CTC Viterbi alignment to compute accurate frame durations for each phoneme.
"""

from dataclasses import dataclass
import math
import numpy as np
import torch

from .text import PHONE_SET, PUNCTUATION, SP, UNK


@dataclass(frozen=True)
class AlignmentSettings:
    onset_offset_seconds: float = -0.015  # 15 ms onset lead
    min_pause_frames: int = 6             # ~64 ms pause threshold
    energy_window: int = 512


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
    # State 2k + 1 belongs to token k
    token_frames = [0] * num_tokens
    for s in path:
        if s % 2 == 1:
            tok_idx = (s - 1) // 2
            if 0 <= tok_idx < num_tokens:
                token_frames[tok_idx] += 1

    # Ensure every token has at least 1 frame
    durations = [max(1, f) for f in token_frames]
    curr_sum = sum(durations)
    diff = target_frames - curr_sum

    # Adjust diff on tokens with the most frames
    idx = 0
    step = 1 if diff > 0 else -1
    while diff != 0:
        if step > 0 or durations[idx] > 1:
            durations[idx] += step
            diff -= step
        idx = (idx + 1) % num_tokens

    assert sum(durations) == target_frames
    return durations
