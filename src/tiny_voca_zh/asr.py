"""Unified Chinese ASR and Character Error Rate (CER) evaluation for tiny-voca-zh.

Single source of truth used by teacher audio screening, evaluation benchmarks,
forced alignment, and automated training verification gates.
"""

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Optional

import numpy as np
import zhconv

from .tn import normalize_text

PARAFORMER_SNAPSHOT = (
    Path.home()
    / ".cache/modelscope/models/iic--speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch/snapshots/master"
)


@dataclass(frozen=True)
class ASRToken:
    text: str
    start_sec: float
    end_sec: float


@dataclass(frozen=True)
class ASRResult:
    text: str
    tokens: list[ASRToken] = field(default_factory=list)
    backend: str = "paraformer"


class ASRBackend:
    """Unified wrapper over FunASR SeacoParaformer (preferred) or Faster-Whisper."""

    def __init__(self, backend: str, model, model_name: str):
        self.backend = backend
        self.model = model
        self.model_name = model_name


def _clean_paraformer_text(raw: str) -> str:
    """Join Paraformer space-separated tokens and BPE @@ continuations cleanly."""
    if not raw:
        return ""
    text = raw.replace("@@ ", "").replace("@@", "")
    # Remove spaces between CJK characters while keeping spaces around ASCII words
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    return text.strip()


def normalize_for_cer(text: str) -> str:
    """Normalize reference or hypothesis text identically for CER computation."""
    if not text:
        return ""
    cleaned = _clean_paraformer_text(text)
    norm = normalize_text(cleaned)
    norm = zhconv.convert(norm, "zh-cn")
    return re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]", "", norm).lower()


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Levenshtein Character Error Rate (CER) on normalized text."""
    r = list(normalize_for_cer(reference))
    h = list(normalize_for_cer(hypothesis))
    if not r:
        return 0.0 if not h else 1.0

    n, m = len(r), len(h)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        rc = r[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == h[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m] / n


def load_asr(backend: str = "auto", device: str = "cpu", whisper_size: str = "base") -> ASRBackend:
    """Load unified prompt-free Chinese ASR backend.

    Prefers FunASR Paraformer-zh (`paraformer-zh` / SeacoParaformer) for highest
    Mandarin accuracy and native character-level timestamps.
    """
    if backend in ("auto", "paraformer"):
        try:
            from funasr import AutoModel

            target = str(PARAFORMER_SNAPSHOT) if PARAFORMER_SNAPSHOT.exists() else "paraformer-zh"
            model = AutoModel(
                model=target,
                device=device,
                disable_update=True,
                disable_pbar=True,
                log_level="ERROR",
            )
            return ASRBackend("paraformer", model, "paraformer-zh")
        except Exception as exc:
            if backend == "paraformer":
                raise RuntimeError(f"Failed to load FunASR paraformer-zh: {exc}") from exc

    from faster_whisper import WhisperModel

    model = WhisperModel(whisper_size, device="cpu", compute_type="int8")
    return ASRBackend("whisper", model, f"faster-whisper-{whisper_size}")


def _to_16k_mono(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    wave = np.asarray(audio, dtype=np.float32)
    if wave.ndim > 1:
        wave = wave.mean(axis=-1)
    if sample_rate != 16000 and len(wave) > 0:
        import scipy.signal

        target_len = max(1, int(round(len(wave) * 16000 / sample_rate)))
        wave = scipy.signal.resample(wave, target_len).astype(np.float32)
    return wave


def transcribe_asr(
    asr: ASRBackend,
    audio: np.ndarray,
    sample_rate: int = 24000,
    with_timestamps: bool = False,
) -> ASRResult:
    """Run prompt-free Chinese ASR transcription on a waveform."""
    wave_16k = _to_16k_mono(audio, sample_rate)
    if len(wave_16k) < 160 or float(np.max(np.abs(wave_16k))) < 1e-4:
        return ASRResult(text="", tokens=[], backend=asr.backend)

    if asr.backend == "paraformer":
        outputs = asr.model.generate(input=wave_16k)
        if not outputs:
            return ASRResult(text="", tokens=[], backend="paraformer")
        item = outputs[0]
        raw_text = str(item.get("text", "")).strip()
        clean_text = _clean_paraformer_text(raw_text)
        tokens: list[ASRToken] = []
        if with_timestamps:
            raw_tokens = raw_text.split()
            timestamps = item.get("timestamp") or []
            for tok, ts in zip(raw_tokens, timestamps):
                clean_tok = zhconv.convert(tok.replace("@@", ""), "zh-cn")
                clean_tok = re.sub(r"[^\w\u4e00-\u9fff]", "", clean_tok)
                if not clean_tok or len(ts) < 2:
                    continue
                start_sec = float(ts[0]) / 1000.0
                end_sec = float(ts[1]) / 1000.0
                if end_sec > start_sec:
                    tokens.append(ASRToken(clean_tok, start_sec, end_sec))
        return ASRResult(text=clean_text, tokens=tokens, backend="paraformer")

    # Faster-Whisper fallback (strictly no initial_prompt)
    segments, _ = asr.model.transcribe(
        wave_16k,
        language="zh",
        beam_size=5,
        temperature=0.0,
        word_timestamps=with_timestamps,
    )
    segments = list(segments)
    raw_text = "".join(s.text for s in segments).strip()
    clean_text = zhconv.convert(raw_text, "zh-cn")
    tokens = []
    if with_timestamps:
        for seg in segments:
            for w in getattr(seg, "words", None) or []:
                clean_w = re.sub(r"[^\w\u4e00-\u9fff]", "", zhconv.convert(w.word, "zh-cn"))
                if not clean_w or (w.end - w.start) < 0.01:
                    continue
                tokens.append(ASRToken(clean_w, float(w.start), float(w.end)))
    return ASRResult(text=clean_text, tokens=tokens, backend="whisper")
