"""Inference and speech generation for tiny-voca-zh."""

import argparse
import os
from pathlib import Path
import re
import soundfile as sf
import torch

from .config import CHECKPOINT_FORMAT, Config
from .model import TinyVocaZh, UtteranceTooLong
from .text import NothingToPronounce, frontend_fingerprint, phonemize

PEAK = 0.99

# Sentence endings for Chinese: 。！？；… and Western .!?;
_SENTENCE_SPLIT = re.compile(r'([。！？!?；;\n]+)')
_CLAUSE_SPLIT = re.compile(r'([，,、—]+)')
_CLOSING_PUNCT = "”’'\")）】》"


def load_model(path, device="cpu", check_frontend=True):
    """Load a trained tiny-voca-zh checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format: {state.get('format_version')}")
    if check_frontend and state.get("frontend", {}).get("fingerprint") != frontend_fingerprint():
        raise ValueError("checkpoint was trained with a different phoneme inventory or front end")
    cfg = Config.from_dict(state["config"])
    model = TinyVocaZh(cfg)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def sentences(text: str) -> list[str]:
    """Split Chinese text into sentences according to punctuation."""
    text = text.strip()
    if not text:
        return []
    
    parts = _SENTENCE_SPLIT.split(text)
    results = []
    
    current = ""
    for i in range(0, len(parts), 2):
        chunk = parts[i].strip()
        punct = parts[i + 1] if i + 1 < len(parts) else ""
        if chunk or punct:
            sent = (chunk + punct).strip()
            if sent:
                results.append(sent)

    return [s for s in results if any(c.isalnum() or '\u4e00' <= c <= '\u9fff' for c in s)]


def finished(text: str) -> str:
    """Ensure sentence ends with punctuation so speech does not break abruptly."""
    body = text.strip()
    if not body:
        return text
    last_char = body.rstrip(_CLOSING_PUNCT)[-1:]
    if last_char in "。！？!?；;，,……—":
        return body
    return body + "。"


def split_long_clause(clause: str) -> list[str]:
    """Split a long clause into smaller chunks if necessary."""
    parts = _CLAUSE_SPLIT.split(clause)
    if len(parts) > 1:
        res = []
        for i in range(0, len(parts), 2):
            c = parts[i].strip()
            p = parts[i + 1] if i + 1 < len(parts) else ""
            if c:
                res.append(c + p)
        return res
    # Fallback: split in half
    n = len(clause)
    if n <= 1:
        return [clause]
    half = n // 2
    return [clause[:half], clause[half:]]


def limit_peak(wave: torch.Tensor, peak: float = PEAK) -> torch.Tensor:
    """Scale down waveform when loudest sample exceeds peak to prevent clipping."""
    if wave.numel() == 0:
        return wave
    loudest = float(wave.abs().max())
    if loudest > peak and loudest > 0:
        return wave * (peak / loudest)
    return wave


def _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range):
    device = next(model.parameters()).device
    tokens = torch.tensor([phones.ids], device=device)
    tones = torch.tensor([phones.tones], device=device)
    speaker_id = model.config.speakers.index(voice) if voice in model.config.speakers else 0
    speaker = torch.tensor([speaker_id], device=device)
    audio, lengths, details = model.synthesize(
        tokens, tones, torch.tensor([len(phones)], device=device),
        speaker, speed, pitch_shift, seed, pitch_range
    )
    if not torch.isfinite(audio).all():
        raise RuntimeError("model produced non-finite audio")
    return audio[0, :int(lengths[0])].cpu(), details


def speak(model, text: str, voice: str = "F1", speed: float = 1.0, pitch_shift: float = 0.0, seed: int = 0, pitch_range: float = 1.0):
    """Synthesize speech for a single sentence."""
    phones = phonemize(finished(text))
    if len(phones) > model.config.max_tokens:
        raise ValueError("text is too long for one utterance; use speak_text to split into sentences")
    wave, details = _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range)
    return wave, phones, details


def speak_text(model, text: str, voice: str = "F1", speed: float = 1.0, pitch_shift: float = 0.0, seed: int = 0, pitch_range: float = 1.0, peak: float = PEAK):
    """Synthesize speech for text of arbitrary length by joining sentences."""
    sents = sentences(text)
    if not sents:
        raise NothingToPronounce(f"no readable Chinese content in {text!r}")

    audio_chunks = []
    utterances = []

    for sent in sents:
        sent_finished = finished(sent)
        try:
            phones = phonemize(sent_finished)
            if len(phones) > model.config.max_tokens - 10:
                # Subdivide
                sub_chunks = split_long_clause(sent_finished)
                for sub in sub_chunks:
                    p = phonemize(finished(sub))
                    w, d = _voice(model, p, voice, speed, pitch_shift, seed, pitch_range)
                    audio_chunks.append(w)
                    utterances.append(p)
            else:
                w, d = _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range)
                audio_chunks.append(w)
                utterances.append(phones)
        except NothingToPronounce:
            continue

    if not audio_chunks:
        raise NothingToPronounce("no pronounceable audio produced")

    joined = torch.cat(audio_chunks, dim=-1)
    if peak is not None:
        joined = limit_peak(joined, peak)
    return joined, utterances


def main():
    parser = argparse.ArgumentParser(description="Mandarin Chinese Text-to-Speech CLI (tiny-voca-zh)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to .pt checkpoint")
    parser.add_argument("--text", type=str, default="你好，世界！这是超轻量级汉语语音合成系统。")
    parser.add_argument("--voice", type=str, default="F1", choices=["F1", "M1", "F2", "M2"])
    parser.add_argument("--output", type=Path, default=Path("output.wav"))
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch-shift", type=float, default=0.0)
    parser.add_argument("--pitch-range", type=float, default=1.0)
    args = parser.parse_args()

    cfg = Config()
    if args.checkpoint and args.checkpoint.exists():
        model = load_model(args.checkpoint, "cpu", check_frontend=False)
    else:
        print("[INFO] No checkpoint specified or found. Using initialized TinyVocaZh model architecture.")
        model = TinyVocaZh(cfg).eval()

    print(f"Synthesizing: {args.text}")
    audio, _ = speak_text(
        model, args.text, voice=args.voice,
        speed=args.speed, pitch_shift=args.pitch_shift, pitch_range=args.pitch_range
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), audio.numpy(), cfg.sample_rate)
    print(f"Saved audio to {args.output} ({len(audio)/cfg.sample_rate:.2f}s, {cfg.sample_rate}Hz)")


if __name__ == "__main__":
    main()
