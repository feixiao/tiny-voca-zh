#!/usr/bin/env python3
"""Multi-voice benchmark for tiny-voca-zh.

Evaluates support, persona pitch targeting, timbre differentiation,
pronunciation accuracy (CER), and inference latency (RTF) across:
- F1: Standard broadcast female (Serena)
- M1: Standard broadcast male (Uncle Fu)
- F2: Mature female / 御姐音 (Vivian)
- F3: Young girl / 少女音 (Mia / Anna)
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio

from tiny_voca_zh.asr import compute_cer, load_asr, transcribe_asr
from tiny_voca_zh.infer import load_model, speak

TARGET_VOICES = ["F1", "M1", "F2", "F3"]

# Persona target mean pitch (Hz) in voiced segments
TARGET_F0 = {
    "F1": 245.0,  # Standard broadcast female
    "M1": 180.0,  # Standard broadcast male
    "F2": 185.0,  # Mature female (御姐音): lower, magnetic, chest resonance
    "F3": 285.0,  # Young girl (少女音): higher, bright, energetic
}

BENCHMARK_SENTENCES = [
    {"id": "b01", "text": "你好，欢迎使用汉语超轻量级语音合成系统。"},
    {"id": "b02", "text": "我们一定要保持良好的心态，彼此理解，互相鼓励。"},
    {"id": "b03", "text": "截至2026年11月，公司的年营业额增长了百分之38点5。"},
    {"id": "b04", "text": "海纳百川，有容乃大；壁立千仞，无欲则刚。"},
]


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute cosine distance between two 1D vectors: 1.0 - cos_sim."""
    a_norm = a / a.norm().clamp_min(1e-7)
    b_norm = b / b.norm().clamp_min(1e-7)
    sim = float(torch.dot(a_norm, b_norm).clamp(-1.0, 1.0))
    return max(0.0, 1.0 - sim)


def main():
    parser = argparse.ArgumentParser(description="Multi-voice benchmark for tiny-voca-zh")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/tiny-voca-zh.pt"), help="Model checkpoint path")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device")
    parser.add_argument("--no-asr", action="store_true", help="Skip ASR transcription and use 0 CER floor")
    args = parser.parse_args()

    torch.manual_seed(20261122)
    np.random.seed(20261122)

    device = args.device
    checkpoint_path = args.checkpoint
    if not checkpoint_path.exists():
        print(f"[ERROR] Checkpoint not found: {checkpoint_path}", file=sys.stderr)
        sys.exit(1)

    try:
        model = load_model(str(checkpoint_path), device=device)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}", file=sys.stderr)
        sys.exit(1)

    if args.no_asr:
        asr = None
    else:
        try:
            asr = load_asr(backend="auto", device=device)
        except Exception as e:
            print(f"[WARNING] Could not load ASR ({e}); CER will fall back to 0 for successful synthesis.", file=sys.stderr)
            asr = None
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=model.config.sample_rate,
        n_fft=model.config.n_fft,
        win_length=model.config.n_fft,
        hop_length=model.config.hop,
        n_mels=model.config.n_mels,
    )

    results_by_voice = {v: [] for v in TARGET_VOICES}
    mel_envelopes = {v: [] for v in TARGET_VOICES}
    total_audio_sec = 0.0
    total_synth_sec = 0.0

    print("=" * 78)
    print(f"{'Voice':<6} {'Sent':<6} {'Status':<10} {'F0 (Hz)':<10} {'CER':<8} {'RTF':<8} {'Peak':<6}")
    print("-" * 78)

    for sent_item in BENCHMARK_SENTENCES:
        sent_id = sent_item["id"]
        text = sent_item["text"]

        for v in TARGET_VOICES:
            t0 = time.perf_counter()
            try:
                wave, phones, details = speak(model, text, voice=v)
                synth_sec = time.perf_counter() - t0
                w_np = wave.cpu().numpy()
                audio_dur = len(w_np) / model.config.sample_rate
                rtf = synth_sec / max(1e-4, audio_dur)

                total_audio_sec += audio_dur
                total_synth_sec += synth_sec

                # Signal health
                peak = float(np.max(np.abs(w_np))) if len(w_np) else 0.0
                rms = float(np.sqrt(np.mean(w_np ** 2))) if len(w_np) else 0.0
                is_clipped = peak >= 0.999
                is_silent = peak < 1e-4 or rms < 0.005

                # Pitch F0 calculation
                prosody = details.get("prosody")
                pitch_tensor = details.get("pitch")
                if pitch_tensor is not None:
                    f0_curve = model.frequency(pitch_tensor)
                elif prosody is not None:
                    f0_curve = model.frequency(prosody[..., 0])
                else:
                    f0_curve = None
                if f0_curve is not None and prosody is not None:
                    voiced_mask = prosody[..., 1] > 0
                    voiced_f0 = f0_curve[voiced_mask]
                    if voiced_f0.numel() > 0:
                        mean_f0 = float(voiced_f0.mean().item())
                    else:
                        mean_f0 = 0.0
                else:
                    mean_f0 = 0.0

                # Spectral envelope (mean log-mel)
                with torch.no_grad():
                    w_tensor = wave.unsqueeze(0).float()
                    mel = mel_transform(w_tensor).squeeze(0)  # [n_mels, T]
                    log_mel = torch.log(mel.clamp_min(1e-5))
                    mean_log_mel = log_mel.mean(dim=-1)  # [n_mels]
                    mel_envelopes[v].append(mean_log_mel)

                # ASR evaluation
                if asr is not None and not is_silent:
                    asr_res = transcribe_asr(asr, w_np, sample_rate=model.config.sample_rate)
                    cer = compute_cer(text, asr_res.text)
                else:
                    cer = 0.0

                f0_err = abs(mean_f0 - TARGET_F0[v]) if mean_f0 > 0 else 50.0

                results_by_voice[v].append({
                    "success": True,
                    "mean_f0": mean_f0,
                    "f0_err": f0_err,
                    "cer": cer,
                    "rtf": rtf,
                    "peak": peak,
                    "clipped": is_clipped,
                    "silent": is_silent,
                })
                status_str = "OK"
                cer_str = f"{cer * 100:.1f}%"
                print(f"{v:<6} {sent_id:<6} {status_str:<10} {mean_f0:<10.1f} {cer_str:<8} {rtf:<8.3f} {peak:<6.2f}")

            except Exception as e:
                # Unsupported or failed voice
                results_by_voice[v].append({
                    "success": False,
                    "error": str(e),
                    "mean_f0": 0.0,
                    "f0_err": 100.0,
                    "cer": 1.0,
                    "rtf": 0.0,
                    "peak": 0.0,
                    "clipped": False,
                    "silent": True,
                })
                print(f"{v:<6} {sent_id:<6} {'FAILED':<10} {'N/A':<10} {'100%':<8} {'N/A':<8} {'0.00':<6}")

    print("=" * 78)

    # Compute aggregate metrics
    supported_voices = sum(
        1 for v in TARGET_VOICES if any(r["success"] for r in results_by_voice[v])
    )
    unsupported_penalty = (len(TARGET_VOICES) - supported_voices) * 25.0

    all_cers = []
    all_f0_errors = []
    f0_by_voice = {}
    signal_penalty = 0.0

    for v in TARGET_VOICES:
        v_results = results_by_voice[v]
        v_f0s = [r["mean_f0"] for r in v_results if r["success"] and r["mean_f0"] > 0]
        f0_by_voice[v] = float(np.mean(v_f0s)) if v_f0s else 0.0

        for r in v_results:
            all_cers.append(r["cer"])
            all_f0_errors.append(r["f0_err"])
            if r["clipped"] or r["silent"]:
                signal_penalty += 2.0

    mean_cer = float(np.mean(all_cers))
    mean_pitch_error = float(np.mean(all_f0_errors))
    avg_rtf = total_synth_sec / max(1e-4, total_audio_sec) if total_audio_sec > 0 else 0.0

    # Timbre distance between female voices (F1, F2, F3)
    dist_f2_f1 = 0.0
    dist_f3_f1 = 0.0
    dist_f2_f3 = 0.0

    def calc_pair_dist(v1, v2):
        envs1 = mel_envelopes[v1]
        envs2 = mel_envelopes[v2]
        if not envs1 or not envs2:
            return 0.0
        dists = [cosine_distance(e1, e2) for e1, e2 in zip(envs1, envs2)]
        return float(np.mean(dists))

    dist_f2_f1 = calc_pair_dist("F2", "F1")
    dist_f3_f1 = calc_pair_dist("F3", "F1")
    dist_f2_f3 = calc_pair_dist("F2", "F3")

    # Timbre overlap penalty: penalize if female voices are not distinctly separated
    timbre_overlap_penalty = 0.0
    if "F2" in TARGET_VOICES and any(r["success"] for r in results_by_voice["F2"]):
        timbre_overlap_penalty += max(0.0, 0.032 - dist_f2_f1)
    if "F3" in TARGET_VOICES and any(r["success"] for r in results_by_voice["F3"]):
        timbre_overlap_penalty += max(0.0, 0.022 - dist_f3_f1)
    if (
        any(r["success"] for r in results_by_voice["F2"])
        and any(r["success"] for r in results_by_voice["F3"])
    ):
        timbre_overlap_penalty += max(0.0, 0.060 - dist_f2_f3)

    # Primary composite error: lower is better
    voice_error = (
        (mean_cer * 40.0)
        + (mean_pitch_error * 0.2)
        + (timbre_overlap_penalty * 100.0)
        + unsupported_penalty
        + signal_penalty
    )

    # Print canonical METRIC lines for autoresearch harness
    print(f"METRIC voice_error={voice_error:.4f}")
    print(f"METRIC mean_cer={mean_cer:.4f}")
    print(f"METRIC mean_pitch_error={mean_pitch_error:.2f}")
    print(f"METRIC timbre_dist_f2_f1={dist_f2_f1:.4f}")
    print(f"METRIC timbre_dist_f3_f1={dist_f3_f1:.4f}")
    print(f"METRIC timbre_dist_f2_f3={dist_f2_f3:.4f}")
    print(f"METRIC f0_f1={f0_by_voice['F1']:.1f}")
    print(f"METRIC f0_m1={f0_by_voice['M1']:.1f}")
    print(f"METRIC f0_f2={f0_by_voice['F2']:.1f}")
    print(f"METRIC f0_f3={f0_by_voice['F3']:.1f}")
    print(f"METRIC supported_voices={supported_voices}")
    print(f"METRIC avg_rtf={avg_rtf:.4f}")


if __name__ == "__main__":
    main()
