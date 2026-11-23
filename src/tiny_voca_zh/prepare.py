"""Acoustic feature preparation for tiny-voca-zh.

Computes waveform, log-mel spectrogram, F0 (pitch tracking), voicing, and energy.
"""

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from .config import Config
from .infer import canonical_speaker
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

    # Frame-level waveform RMS energy centered at i * hop (aligned with config energy_mean=-4.0)
    padded_wave = torch.nn.functional.pad(wave_tensor, (c.n_fft // 2, c.n_fft // 2))
    framed = padded_wave.unfold(0, c.n_fft, c.hop)[:frames]
    win_sq = window ** 2
    rms = torch.sqrt(((framed ** 2) * win_sq).sum(dim=1) / win_sq.sum().clamp_min(1e-9))
    energy = torch.log(rms.clamp_min(1e-5))

    # Speaker-aware F0 tracking limits with customized window length and octave rescue
    spk_canonical = canonical_speaker(speaker)
    if spk_canonical.startswith("M"):
        f0_min, f0_max, ref_hz, pyin_frame_length = 55.0, 320.0, 160.0, 2048
    elif spk_canonical in ("F2", "YUJIE", "VIVIAN", "ELENA"):
        f0_min, f0_max, ref_hz, pyin_frame_length = 85.0, 360.0, 180.0, 1536
    elif spk_canonical in ("F3", "SHAONV", "MIA", "ANNA"):
        f0_min, f0_max, ref_hz, pyin_frame_length = 130.0, 520.0, 280.0, c.n_fft
    else:  # F1 and standard female default
        f0_min, f0_max, ref_hz, pyin_frame_length = 100.0, 420.0, 220.0, c.n_fft

    energy_np = energy.numpy()[:frames]
    energy_gate = energy_np > max(-7.5, float(np.percentile(energy_np, 95)) - 4.2)

    try:
        import librosa
        import scipy.signal

        f0_raw, vf_raw, vp_raw = librosa.pyin(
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
        f0_raw = f0_raw[:frames]
        vf = np.nan_to_num(vf_raw, nan=0.0)[:frames]
        vp = np.nan_to_num(vp_raw, nan=0.0)[:frames]

        # Vectorized normalized FFT autocorrelation per frame to rescue voiced dropouts and subharmonic locks
        ac_pad = np.pad(wave, (pyin_frame_length // 2, pyin_frame_length // 2))
        stride = ac_pad.strides[0]
        ac_win = np.hanning(pyin_frame_length).astype(np.float32)
        xw = np.lib.stride_tricks.as_strided(
            ac_pad,
            shape=(frames, pyin_frame_length),
            strides=(c.hop * stride, stride),
        ) * ac_win
        nfft_ac = 2 * pyin_frame_length
        fx = np.fft.rfft(xw, n=nfft_ac, axis=1)
        ac = np.fft.irfft(fx * np.conj(fx), n=nfft_ac, axis=1)[:, :pyin_frame_length]
        ac_norm = ac / (ac[:, :1] + 1e-12)

        lag_min = max(1, int(c.sample_rate / f0_max))
        lag_max = min(pyin_frame_length - 1, int(c.sample_rate / f0_min))
        ac_slice = ac_norm[:, lag_min : lag_max + 1]
        best_rel = np.argmax(ac_slice, axis=1)
        peak_lag = lag_min + best_rel
        peak_val = ac_slice[np.arange(frames), best_rel]
        f0_ac = c.sample_rate / peak_lag.astype(np.float32)

        # Prefer fundamental over 2x subharmonic when half-lag autocorrelation is nearly as strong
        half_lag = np.maximum(lag_min, peak_lag // 2)
        half_val = ac_norm[np.arange(frames), half_lag]
        f0_ac_clean = np.where(
            (peak_lag >= 2 * lag_min) & (half_val >= 0.92 * peak_val) & (half_val > 0.50),
            c.sample_rate / half_lag.astype(np.float32),
            f0_ac,
        )

        voiced_bool = ((vf > 0.5) | (vp > 0.15) | (peak_val > 0.48)) & energy_gate
        voiced_flag = voiced_bool.astype(np.float32)

        f0_out = np.where(np.isfinite(f0_raw), f0_raw, f0_ac_clean).astype(np.float32)
        pyin_lag = np.clip(np.round(c.sample_rate / np.maximum(f0_out, f0_min)).astype(np.int64), lag_min, lag_max)
        pyin_ac = ac_norm[np.arange(frames), pyin_lag]
        bad_pyin = (~np.isfinite(f0_raw)) | (
            (peak_val > 0.50)
            & (
                (pyin_ac < 0.75 * peak_val)
                | (np.abs(np.log2(np.maximum(f0_out, 1.0) / f0_ac_clean)) > 0.45)
            )
        )
        f0_out = np.where(bad_pyin & (peak_val > 0.45), f0_ac_clean, f0_out)
        if int(voiced_bool.sum()) >= 3:
            f0_out[voiced_bool] = scipy.signal.medfilt(f0_out[voiced_bool], kernel_size=3)
        f0 = np.where(voiced_bool, f0_out, ref_hz)[:frames]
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
            spk = canonical_speaker(row.get("speaker", "F1"))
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
            spk = canonical_speaker(args.speaker)
            for v in ("F1", "M1", "F2", "F3", "M2"):
                if af.stem.endswith(f"_{v}"):
                    spk = v
                    break
            work_items.append((af, af.stem, spk))

    cached = {}
    max_idx = -1
    if out_manifest.exists():
        with out_manifest.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    cid = rec.get("id")
                    rel_p = rec.get("path")
                    if (
                        cid
                        and rel_p
                        and (args.output / rel_p).exists()
                        and rec.get("acoustic") == cfg.acoustic_fingerprint
                    ):
                        cached[cid] = rec
                        m = re.match(r"feat_(\d+)\.pt", rel_p)
                        if m:
                            max_idx = max(max_idx, int(m.group(1)))
                except Exception:
                    pass

    pending_items = []
    cached_count = 0
    for item in work_items:
        cid = item[1]
        if cid in cached:
            cached_count += 1
        else:
            pending_items.append(item)

    if cached_count > 0:
        print(f"Reusing {cached_count}/{len(work_items)} existing features (matching acoustic fingerprint).")

    new_results = {}
    if pending_items:
        print(f"Extracting features for {len(pending_items)} new audio files...")
        jobs = [
            (max_idx + 1 + i, af, clip_id, spk, args.output, cfg)
            for i, (af, clip_id, spk) in enumerate(pending_items)
        ]
        max_workers = min(os.cpu_count() or 4, 16)
        from concurrent.futures import ProcessPoolExecutor
        print(f"Extracting features across {max_workers} worker processes...")
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for i, r in enumerate(pool.map(_process_one, jobs, chunksize=16)):
                if r is not None:
                    new_results[r["id"]] = r
                if (i + 1) % 2000 == 0 or (i + 1) == len(jobs):
                    print(f"[prepare] {i + 1}/{len(jobs)} ({((i + 1)/len(jobs))*100:.1f}%) features extracted...")

    written = 0
    with out_manifest.open("w", encoding="utf-8") as stream:
        for af, clip_id, spk in work_items:
            r = cached.get(clip_id) or new_results.get(clip_id)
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
