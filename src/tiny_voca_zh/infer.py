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

# Sentence endings for Chinese: 。！？!?；;\n and Western .!?;
_SENTENCE_SPLIT = re.compile(r'([。！？!?；;\n]+[”’\'"\)）】》]*)')
_CLAUSE_SPLIT = re.compile(r'([，,、—：:]+)')
_CLOSING_PUNCT = "”’'\")）】》"
DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent.parent / "weights" / "tiny-voca-zh.pt"
AVAILABLE_VOICES: tuple[str, ...] = ("F1", "M1", "F2", "F3")
RESERVED_VOICES: tuple[str, ...] = ("M2",)

VOICE_PROFILES = {
    "F1": {
        "speaker_slot": "F1",
        "speed": 1.0,
        "pitch_shift": -0.0265,
        "pitch_range": 1.0,
        "timbre_tilt": 0.0,
        "name": "标准女声 (Serena)",
    },
    "M1": {
        "speaker_slot": "M1",
        "speed": 1.0,
        "pitch_shift": 0.0710,
        "pitch_range": 1.0,
        "timbre_tilt": 0.0,
        "name": "标准男声 (Uncle Fu)",
    },
    "F2": {
        "speaker_slot": "F1",
        "speed": 0.985,
        "pitch_shift": -0.3036,
        "pitch_range": 0.95,
        "timbre_tilt": 0.35,
        "name": "成熟御姐 (Vivian/Elena)",
    },
    "F3": {
        "speaker_slot": "F1",
        "speed": 1.03,
        "pitch_shift": 0.1165,
        "pitch_range": 1.20,
        "timbre_tilt": -0.52,
        "name": "清脆少女 (Mia/Anna)",
    },
}

VOICE_ALIASES = {
    "F1": "F1", "FEMALE": "F1", "F": "F1", "SERENA": "F1", "标准女声": "F1", "女声": "F1",
    "M1": "M1", "MALE": "M1", "M": "M1", "UNCLE_FU": "M1", "标准男声": "M1", "男声": "M1",
    "F2": "F2", "YUJIE": "F2", "VIVIAN": "F2", "ELENA": "F2", "御姐": "F2", "御姐音": "F2",
    "F3": "F3", "SHAONV": "F3", "MIA": "F3", "ANNA": "F3", "少女": "F3", "少女音": "F3",
}

def load_model(path=None, device="cpu", check_frontend=False):
    """Load a trained tiny-voca-zh checkpoint."""
    if path is None:
        path = DEFAULT_WEIGHTS
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {path}. Please ensure weights/tiny-voca-zh.pt exists.")

    state = torch.load(path, map_location="cpu", weights_only=True)
    if check_frontend and "frontend" in state:
        from .text import frontend_fingerprint
        ckpt_fp = state["frontend"].get("fingerprint")
        curr_fp = frontend_fingerprint()
        if ckpt_fp and ckpt_fp != curr_fp:
            raise ValueError(f"Frontend fingerprint mismatch: checkpoint has {ckpt_fp}, current frontend is {curr_fp}")

    cfg_kwargs = {}
    if "config" in state and isinstance(state["config"], dict):
        if "speakers" in state["config"]:
            cfg_kwargs["speakers"] = tuple(state["config"]["speakers"])
    cfg = Config(**cfg_kwargs)
    model = TinyVocaZh(cfg)
    raw_weights = state["model"] if isinstance(state, dict) and "model" in state else state
    try:
        model.load_state_dict(raw_weights, strict=True)
    except RuntimeError:
        filtered = {
            k: v for k, v in raw_weights.items()
            if k in model.state_dict() and model.state_dict()[k].shape == v.shape
        }
        model.load_state_dict(filtered, strict=False)
    if isinstance(state, dict):
        trained = state.get("trained_speakers")
        if isinstance(trained, (list, tuple)):
            model.trained_speakers = tuple(canonical_speaker(s) for s in trained)
        samples = state.get("voice_samples")
        if isinstance(samples, dict):
            model.voice_samples = {canonical_speaker(k): int(v) for k, v in samples.items()}
    return model.to(device).eval()


def sentences(text: str) -> list[str]:
    """Split Chinese text into sentences according to punctuation."""
    text = text.strip()
    if not text:
        return []

    parts = _SENTENCE_SPLIT.split(text)
    results = []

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


def canonical_speaker(speaker: str, default: str = "F1") -> str:
    """Normalize a voice name or alias into its canonical speaker ID."""
    raw = str(speaker).strip().upper()
    if not raw:
        return default
    return VOICE_ALIASES.get(raw, raw)

def native_speakers(model, trained_speakers=None) -> set[str]:
    """Return canonical AVAILABLE_VOICES that have natively trained speaker slots on `model`."""
    if model is None:
        return set()
    model_speakers = tuple(model.config.speakers)
    explicit = trained_speakers if trained_speakers is not None else getattr(model, "trained_speakers", None)
    if explicit is not None:
        return {
            canonical_speaker(s)
            for s in explicit
            if canonical_speaker(s) in model_speakers and canonical_speaker(s) in AVAILABLE_VOICES
        }
    if "F3" in model_speakers:
        return {s for s in model_speakers if s in AVAILABLE_VOICES}
    return set()


def _native_profile(canonical: str) -> dict:
    return {
        "speaker_slot": canonical,
        "speed": 1.0,
        "pitch_shift": 0.0,
        "pitch_range": 1.0,
        "timbre_tilt": 0.0,
        "name": VOICE_PROFILES[canonical]["name"],
    }


def voice_profiles_for_model(model=None, trained_speakers=None) -> dict[str, dict]:
    """Build per-voice inference profiles: native slots for trained voices, legacy DSP fallback otherwise."""
    natives = native_speakers(model, trained_speakers=trained_speakers)
    return {
        v: (_native_profile(v) if v in natives else dict(VOICE_PROFILES[v]))
        for v in AVAILABLE_VOICES
    }


def resolve_voice_profile(voice: str, model=None) -> dict:
    canonical = canonical_speaker(voice, default="")
    if canonical in RESERVED_VOICES:
        raise ValueError(
            f"Voice {voice!r} is not yet available in tiny-voca-zh. "
            f"Supported voices: {list(AVAILABLE_VOICES)} (F1: Female, M1: Male, F2: 御姐, F3: 少女)."
        )
    if canonical not in VOICE_PROFILES:
        raise ValueError(
            f"Unknown voice {voice!r}. Supported voices: {list(AVAILABLE_VOICES)} (F1: Female, M1: Male, F2: 御姐, F3: 少女)."
        )
    if model is not None and canonical in native_speakers(model):
        return _native_profile(canonical)
    return VOICE_PROFILES[canonical]


def _resolve_speaker(model, voice: str) -> int:
    profile = resolve_voice_profile(voice, model=model)
    target_slot = profile["speaker_slot"]
    if target_slot in model.config.speakers:
        return model.config.speakers.index(target_slot)
    return 0


def _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range, timbre_tilt=None):
    device = next(model.parameters()).device
    tokens = torch.tensor([phones.ids], device=device)
    stress = torch.tensor([phones.stress], device=device)
    profile = resolve_voice_profile(voice, model=model)
    speaker_id = _resolve_speaker(model, voice)
    speaker = torch.tensor([speaker_id], device=device)

    eff_speed = speed * profile.get("speed", 1.0)
    eff_pitch_shift = pitch_shift + profile.get("pitch_shift", 0.0)
    eff_pitch_range = pitch_range * profile.get("pitch_range", 1.0)
    eff_timbre_tilt = profile.get("timbre_tilt", 0.0) if timbre_tilt is None else timbre_tilt

    audio, lengths, details = model.synthesize(
        tokens, stress, torch.tensor([len(phones)], device=device),
        speaker, speed=eff_speed, pitch_shift=eff_pitch_shift,
        seed=seed, pitch_range=eff_pitch_range, timbre_tilt=eff_timbre_tilt
    )
    if not torch.isfinite(audio).all():
        raise RuntimeError("model produced non-finite audio")
    return audio[0, :int(lengths[0])].cpu(), details


def speak(model, text: str, voice: str = "F1", speed: float = 1.0, pitch_shift: float = 0.0, seed: int = 0, pitch_range: float = 1.0, peak: float = PEAK, timbre_tilt: float | None = None):
    """Synthesize speech for a single sentence."""
    phones = phonemize(finished(text))
    if len(phones) > model.config.max_tokens:
        raise ValueError("text is too long for one utterance; use speak_text to split into sentences")
    wave, details = _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range, timbre_tilt=timbre_tilt)
    if peak is not None:
        wave = limit_peak(wave, peak)
    return wave, phones, details


def speak_stream(model, text: str, voice: str = "F1", speed: float = 1.0, pitch_shift: float = 0.0, seed: int = 0, pitch_range: float = 1.0, peak: float = PEAK, timbre_tilt: float | None = None):
    """Yield synthesized audio chunks, phonemes, and synthesis details sentence-by-sentence for streaming."""
    sents = sentences(text)
    if not sents:
        raise NothingToPronounce(f"no readable Chinese content in {text!r}")

    produced = 0
    for sent in sents:
        sent_finished = finished(sent)
        try:
            phones = phonemize(sent_finished)
            candidates = split_long_clause(sent_finished) if len(phones) > model.config.max_tokens - 10 else (None,)
            for sub in candidates:
                if sub is None:
                    p = phones
                else:
                    try:
                        p = phonemize(finished(sub))
                    except NothingToPronounce:
                        continue
                w, d = _voice(model, p, voice, speed, pitch_shift, seed, pitch_range, timbre_tilt=timbre_tilt)
                if peak is not None:
                    w = limit_peak(w, peak)
                produced += 1
                yield w, p, d
        except NothingToPronounce:
            continue
    if produced == 0:
        raise NothingToPronounce("no pronounceable audio produced")


def speak_text(model, text: str, voice: str = "F1", speed: float = 1.0, pitch_shift: float = 0.0, seed: int = 0, pitch_range: float = 1.0, peak: float = PEAK, timbre_tilt: float | None = None):
    """Synthesize speech for text of arbitrary length by joining sentences."""
    audio_chunks = []
    utterances = []
    for w, p, _ in speak_stream(model, text, voice=voice, speed=speed, pitch_shift=pitch_shift, seed=seed, pitch_range=pitch_range, peak=None, timbre_tilt=timbre_tilt):
        audio_chunks.append(w)
        utterances.append(p)
    joined = torch.cat(audio_chunks, dim=-1)
    if peak is not None:
        joined = limit_peak(joined, peak)
    return joined, utterances


def main():
    parser = argparse.ArgumentParser(description="Mandarin Chinese Text-to-Speech CLI (tiny-voca-zh)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to .pt checkpoint")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (e.g. cpu, cuda, mps)")
    parser.add_argument("--peak", type=float, default=PEAK, help="Peak audio amplitude limiter threshold (default: 0.99)")
    parser.add_argument("--text", type=str, default="你好！欢迎使用汉语超轻量级语音合成系统。")
    parser.add_argument("--text-file", type=Path, default=None, help="Path to plain text file to speak")
    parser.add_argument(
        "--voice",
        type=str,
        default="F1",
        help="Voice persona: F1 (标准女声), M1 (标准男声), F2 (成熟御姐音), F3 (清脆少女音). Default: F1."
    )
    parser.add_argument("--output", type=Path, default=Path("output.wav"))
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch-shift", type=float, default=0.0)
    parser.add_argument("--pitch-range", type=float, default=1.0)
    parser.add_argument("--timbre-tilt", type=float, default=None, help="Acoustic spectral tilt override (-1.0 to 1.0)")
    args = parser.parse_args()

    if args.device == "cpu" and torch.get_num_threads() > 2:
        torch.set_num_threads(1)
    ckpt_path = args.checkpoint or DEFAULT_WEIGHTS
    if ckpt_path.exists():
        print(f"[INFO] Loading trained checkpoint from {ckpt_path}")
        model = load_model(ckpt_path, device=args.device, check_frontend=False)
    else:
        print("[WARNING] Trained checkpoint not found. Using initialized model.")
        model = TinyVocaZh(Config()).to(args.device).eval()

    if args.text_file and args.text_file.exists():
        raw_text = args.text_file.read_text(encoding="utf-8").strip()
    else:
        raw_text = args.text

    display_text = raw_text[:60] + "..." if len(raw_text) > 60 else raw_text
    print(f"Synthesizing: {display_text}")
    audio, utts = speak_text(
        model, raw_text, voice=args.voice,
        speed=args.speed, pitch_shift=args.pitch_shift, pitch_range=args.pitch_range,
        timbre_tilt=args.timbre_tilt, peak=args.peak
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), audio.cpu().numpy(), model.config.sample_rate)
    print(f"Saved clear audio to {args.output} ({len(audio)/model.config.sample_rate:.2f}s, {model.config.sample_rate}Hz)")

if __name__ == "__main__":
    main()
