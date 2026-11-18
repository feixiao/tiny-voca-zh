"""Acoustic feature preparation for tiny-voca-zh.

Computes waveform, log-mel spectrogram, F0 (pitch tracking), voicing, and energy.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from .config import Config
from .journal import append, atomic_json, file_hash, json_safe


def extract_features(wave: np.ndarray, config: Config, speaker: str = "F1"):
    """Extract acoustic features from mono float32 waveform with speaker-aware pitch tracking."""
    c = config
    if wave.ndim != 1 or not np.isfinite(wave).all() or not wave.size:
        raise ValueError("expected finite mono audio")

    frames = math.ceil(len(wave) / c.hop)
    if frames < 1:
        raise ValueError("empty audio")

    # Pad wave to integer multiple of hop
    wave = np.pad(wave, (0, frames * c.hop - len(wave))).astype(np.float32)
    wave_tensor = torch.from_numpy(wave)

    # STFT and Mel Spectrogram
    window = torch.hann_window(c.n_fft)
    stft = torch.stft(wave_tensor, n_fft=c.n_fft, hop_length=c.hop, window=window, center=True, pad_mode="constant", return_complex=True)
    mag = torch.view_as_real(stft).square().sum(-1).clamp_min(1e-9).sqrt()

    # Slaney Mel Filterbank
    from .losses import mel_filterbank
    filters = mel_filterbank(c.sample_rate, c.n_fft, c.n_mels)
    mel = torch.log(torch.maximum(filters @ mag[:, :frames], torch.tensor(1e-5))).T  # [frames, n_mels]

    # Frame-level RMS energy
    energy = torch.log(torch.maximum(torch.sqrt((mag[:, :frames] ** 2).mean(dim=0)), torch.tensor(1e-5)))

    # Speaker-aware F0 tracking limits
    is_male = speaker.upper().startswith("M")
    f0_min = 65.0 if is_male else 120.0
    f0_max = 290.0 if is_male else 380.0
    ref_hz = 150.0 if is_male else 230.0

    try:
        import librosa
        import scipy.signal
        f0, voiced_flag, _ = librosa.pyin(
            wave, fmin=f0_min, fmax=f0_max, sr=c.sample_rate,
            frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant"
        )
        voiced_flag = np.nan_to_num(voiced_flag, nan=0.0)[:frames]
        f0_clean = scipy.signal.medfilt(np.nan_to_num(f0, nan=ref_hz), kernel_size=3)[:frames]
        f0 = np.where(voiced_flag > 0.5, f0_clean, ref_hz)[:frames]
    except Exception as e:
        f0 = np.full(frames, ref_hz, dtype=np.float32)
        voiced_flag = (energy.numpy() > -6.0).astype(np.float32)

    log_f0 = np.log(np.maximum(f0 / c.pitch_reference_hz, 1e-4))
    prosody = torch.stack((
        torch.from_numpy(log_f0.astype(np.float32)),
        torch.from_numpy(voiced_flag.astype(np.float32)),
        energy
    ), dim=-1)

    return {
        "wave": wave_tensor,
        "mel": mel,
        "prosody": prosody,
        "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare acoustic features for tiny-voca-zh")
    parser.add_argument("--inputs", type=Path, nargs="+", required=True, help="Audio files or folder")
    parser.add_argument("--output", type=Path, required=True, help="Output features directory")
    parser.add_argument("--speaker", type=str, default="F1")
    args = parser.parse_args()

    cfg = Config()
    args.output.mkdir(parents=True, exist_ok=True)
    out_manifest = args.output / "features.jsonl"

    audio_files = []
    for inp in args.inputs:
        if inp.is_dir():
            audio_files.extend(list(inp.glob("*.wav")) + list(inp.glob("*.flac")))
        else:
            audio_files.append(inp)

    print(f"Found {len(audio_files)} audio files to process.")
    with out_manifest.open("w", encoding="utf-8") as stream:
        for idx, af in enumerate(audio_files):
            try:
                wave, sr = sf.read(str(af))
                if wave.ndim > 1:
                    wave = wave.mean(axis=-1)
                if sr != cfg.sample_rate:
                    import scipy.signal
                    num_samples = int(len(wave) * cfg.sample_rate / sr)
                    wave = scipy.signal.resample(wave, num_samples)

                spk = args.speaker
                for v in ("F1", "M1", "F2", "M2"):
                    if af.stem.endswith(f"_{v}"):
                        spk = v
                        break

                feats = extract_features(wave, cfg, speaker=spk)
                feat_rel_path = f"feat_{idx:06d}.pt"
                feat_full_path = args.output / feat_rel_path
                torch.save({
                    "wave": feats["wave"],
                    "mel": feats["mel"],
                    "prosody": feats["prosody"],
                }, feat_full_path)
                record = {
                    "id": af.stem,
                    "path": feat_rel_path,
                    "frames": feats["frames"],
                    "speaker": spk,
                    "acoustic": cfg.acoustic_fingerprint,
                }
                append(stream, record)
            except Exception as e:
                print(f"Error processing {af}: {e}")

    atomic_json(args.output / "preparation.json", {
        "complete": True,
        "count": len(audio_files),
        "fingerprint": cfg.acoustic_fingerprint,
    })
    print(f"Finished acoustic preparation: saved to {args.output}")


if __name__ == "__main__":
    main()
