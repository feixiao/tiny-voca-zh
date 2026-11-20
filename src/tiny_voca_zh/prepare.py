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

    # Speaker-aware F0 tracking limits and HMM voicing sensitivity
    is_male = speaker.upper().startswith("M")
    f0_min = 60.0 if is_male else 100.0
    f0_max = 320.0 if is_male else 400.0
    ref_hz = 160.0 if is_male else 220.0
    pyin_frame_length = c.n_fft

    energy_np = energy.numpy()[:frames]
    energy_gate = energy_np > max(-6.0, float(np.percentile(energy_np, 95)) - 3.8)

    try:
        import librosa
        import scipy.signal
        f0, voiced_flag, voiced_prob = librosa.pyin(
            wave,
            fmin=f0_min,
            fmax=f0_max,
            sr=c.sample_rate,
            frame_length=pyin_frame_length,
            hop_length=c.hop,
            center=True,
            pad_mode="constant",
            beta_parameters=(2, 10),
            switch_prob=0.04,
            no_trough_prob=0.03,
            fill_na=None,
        )
        vf = np.nan_to_num(voiced_flag, nan=0.0)[:frames]
        vp = np.nan_to_num(voiced_prob, nan=0.0)[:frames]
        voiced_flag = (((vf > 0.5) | (vp > 0.15)) & energy_gate).astype(np.float32)
        f0_clean = scipy.signal.medfilt(np.nan_to_num(f0, nan=ref_hz)[:frames], kernel_size=3)[:frames]
        f0 = np.where(voiced_flag > 0.5, f0_clean, ref_hz)[:frames]
    except Exception:
        f0 = np.full(frames, ref_hz, dtype=np.float32)
        voiced_flag = energy_gate.astype(np.float32)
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


def _resolve_manifest_items(manifest_path: Path, inputs: list[Path]) -> list[tuple[Path, str, str]]:
    """Resolve (audio_path, clip_id, speaker) tuples strictly from a manifest JSONL."""
    items = []
    manifest_dir = manifest_path.parent
    search_dirs = [p for p in inputs if p.is_dir()]
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            clip_id = row["id"]
            spk = row.get("speaker", "F1")
            rel_audio = row.get("audio")
            audio_path = None
            if rel_audio:
                cand = manifest_dir / rel_audio
                if cand.exists():
                    audio_path = cand
                else:
                    cand_name = Path(rel_audio).name
                    for d in search_dirs:
                        if (d / cand_name).exists():
                            audio_path = d / cand_name
                            break
            if audio_path is None:
                for d in search_dirs:
                    for ext in (".wav", ".flac"):
                        cand = d / f"{clip_id}{ext}"
                        if cand.exists():
                            audio_path = cand
                            break
                    if audio_path is not None:
                        break
            if audio_path is None:
                raise FileNotFoundError(f"Audio for manifest id {clip_id!r} not found")
            items.append((audio_path, clip_id, spk))
    return items

def _process_one(item: tuple) -> dict | None:
    idx, af, clip_id, spk, out_dir, cfg = item
    try:
        wave, sr = sf.read(str(af))
        if wave.ndim > 1:
            wave = wave.mean(axis=-1)
        if sr != cfg.sample_rate:
            import scipy.signal
            num_samples = int(len(wave) * cfg.sample_rate / sr)
            wave = scipy.signal.resample(wave, num_samples)

        feats = extract_features(wave, cfg, speaker=spk)
        feat_rel_path = f"feat_{idx:06d}.pt"
        feat_full_path = out_dir / feat_rel_path
        torch.save({
            "wave": feats["wave"],
            "mel": feats["mel"],
            "prosody": feats["prosody"],
        }, feat_full_path)
        return {
            "id": clip_id,
            "path": feat_rel_path,
            "frames": feats["frames"],
            "speaker": spk,
            "acoustic": cfg.acoustic_fingerprint,
        }
    except Exception as e:
        print(f"Error processing {af}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Prepare acoustic features for tiny-voca-zh")
    parser.add_argument("--inputs", type=Path, nargs="*", default=[], help="Audio files or folder")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional manifest JSONL; only process listed clips")
    parser.add_argument("--output", type=Path, required=True, help="Output features directory")
    parser.add_argument("--speaker", type=str, default="F1")
    args = parser.parse_args()

    if not args.inputs and args.manifest is None:
        parser.error("either --inputs or --manifest must be provided")

    cfg = Config()
    args.output.mkdir(parents=True, exist_ok=True)
    out_manifest = args.output / "features.jsonl"

    if args.manifest is not None:
        work_items = _resolve_manifest_items(args.manifest, list(args.inputs))
    else:
        audio_files = []
        for inp in args.inputs:
            if inp.is_dir():
                audio_files.extend(sorted(list(inp.glob("*.wav")) + list(inp.glob("*.flac"))))
            else:
                audio_files.append(inp)
        work_items = []
        for af in audio_files:
            spk = args.speaker
            for v in ("F1", "M1", "F2", "M2"):
                if af.stem.endswith(f"_{v}"):
                    spk = v
                    break
            work_items.append((af, af.stem, spk))

    print(f"Found {len(work_items)} audio files to process.")
    jobs = [(idx, af, clip_id, spk, args.output, cfg) for idx, (af, clip_id, spk) in enumerate(work_items)]
    max_workers = min(os.cpu_count() or 4, 16)
    from concurrent.futures import ProcessPoolExecutor
    print(f"Extracting features across {max_workers} worker processes...")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        results = []
        for i, r in enumerate(pool.map(_process_one, jobs, chunksize=16)):
            results.append(r)
            if (i + 1) % 2000 == 0 or (i + 1) == len(jobs):
                print(f"[prepare] {i + 1}/{len(jobs)} ({((i + 1)/len(jobs))*100:.1f}%) features extracted...")
    written = 0
    with out_manifest.open("w", encoding="utf-8") as stream:
        for r in results:
            if r is not None:
                append(stream, r)
                written += 1
    atomic_json(args.output / "preparation.json", {
        "complete": True,
        "count": written,
        "fingerprint": cfg.acoustic_fingerprint,
    })
    print(f"Finished acoustic preparation: saved {written} items to {args.output}")

if __name__ == "__main__":
    main()
