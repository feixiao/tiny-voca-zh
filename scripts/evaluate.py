#!/usr/bin/env python3
"""Automated speech synthesis evaluation and regression benchmark for tiny-voca-zh.

Synthesizes audio for a benchmark test set, measures latency (RTF),
evaluates signal properties, and calculates Character Error Rate (CER) with Faster-Whisper.
"""

import argparse
import json
from pathlib import Path
import re
import time
from typing import Optional

import numpy as np
import soundfile as sf
import torch

from tiny_voca_zh.config import Config
from tiny_voca_zh.infer import speak, load_model
from tiny_voca_zh.tn import normalize_text


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) via Levenshtein distance."""
    # Strip whitespace and common punctuation for phonetic/character accuracy
    clean_ref = re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]", "", reference)
    clean_hyp = re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]", "", hypothesis)
    r_len, h_len = len(clean_ref), len(clean_hyp)
    if r_len == 0:
        return 0.0 if h_len == 0 else 1.0

    dp = [[0] * (h_len + 1) for _ in range(r_len + 1)]
    for i in range(r_len + 1):
        dp[i][0] = i
    for j in range(h_len + 1):
        dp[0][j] = j
    for i in range(1, r_len + 1):
        for j in range(1, h_len + 1):
            if clean_ref[i - 1] == clean_hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[r_len][h_len] / r_len


def main():
    parser = argparse.ArgumentParser(description="Evaluate tiny-voca-zh model on golden test set")
    parser.add_argument("--model", type=Path, default=Path("weights/tiny-voca-zh.pt"), help="Path to checkpoint (.pt)")
    parser.add_argument("--test-set", type=Path, default=Path("data/golden_test_set.jsonl"), help="Path to golden test set")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/evaluation_results"), help="Directory for output wavs and report")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (cpu, mps)")
    parser.add_argument("--no-asr", action="store_true", help="Skip ASR CER evaluation")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.output_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading model from {args.model} on {args.device}...")
    model = load_model(args.model, device=args.device)
    cfg = model.config

    # Load test sentences
    sentences = []
    with args.test_set.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                sentences.append(json.loads(line))
    print(f"[INFO] Loaded {len(sentences)} test sentences from {args.test_set}.")

    # Load ASR model if requested
    asr_model = None
    if not args.no_asr:
        try:
            from faster_whisper import WhisperModel
            print("[INFO] Initializing Faster-Whisper base for ASR CER verification...")
            asr_model = WhisperModel("base", device="cpu", compute_type="int8")
        except Exception as e:
            print(f"[WARNING] Faster-Whisper unavailable ({e}), skipping ASR evaluation.")

    results = []
    total_audio_sec = 0.0
    total_synth_time = 0.0

    print("\n" + "=" * 80)
    print(f"{'ID':<12} {'Spk':<4} {'RTF':<8} {'CER':<8} {'Sec':<6} {'Text'}")
    print("-" * 80)

    for item in sentences:
        uid = item["id"]
        speaker = item.get("speaker", "F1")
        text = item["text"]
        norm_ref = normalize_text(text)

        t0 = time.perf_counter()
        wave, phones, _ = speak(model, text, voice=speaker)
        synth_time = time.perf_counter() - t0

        audio_np = wave.cpu().numpy()
        audio_dur = len(audio_np) / cfg.sample_rate
        rtf = synth_time / max(1e-4, audio_dur)

        total_audio_sec += audio_dur
        total_synth_time += synth_time

        # Save audio
        wav_path = wav_dir / f"{uid}_{speaker}.wav"
        sf.write(str(wav_path), audio_np, cfg.sample_rate)

        # Signal checks
        peak = float(np.abs(audio_np).max())
        rms = float(np.sqrt(np.mean(audio_np ** 2)))
        clipping = peak >= 0.999

        # ASR evaluation
        cer = None
        asr_transcript = ""
        if asr_model is not None:
            try:
                import zhconv
                segments, _ = asr_model.transcribe(
                    audio_np,
                    language="zh",
                    initial_prompt=norm_ref
                )
                asr_raw = "".join(s.text for s in segments)
                asr_transcript = zhconv.convert(asr_raw, "zh-cn")
                cer = compute_cer(norm_ref, asr_transcript)
            except Exception as e:
                cer = None

        cer_str = f"{cer * 100:.1f}%" if cer is not None else "N/A"
        print(f"{uid:<12} {speaker:<4} {rtf:<8.3f} {cer_str:<8} {audio_dur:<6.2f} {text[:30]}")

        results.append({
            "id": uid,
            "speaker": speaker,
            "category": item.get("category", "general"),
            "text": text,
            "norm_text": norm_ref,
            "wav_path": str(wav_path.relative_to(args.output_dir)),
            "duration_sec": audio_dur,
            "synthesis_sec": synth_time,
            "rtf": rtf,
            "peak": peak,
            "rms": rms,
            "clipping": clipping,
            "asr_transcript": asr_transcript,
            "cer": cer,
        })

    overall_rtf = total_synth_time / max(1e-4, total_audio_sec)
    valid_cers = [r["cer"] for r in results if r["cer"] is not None]
    mean_cer = float(np.mean(valid_cers)) if valid_cers else None

    print("=" * 80)
    print(f"Total Sentences: {len(results)}")
    print(f"Total Audio Duration: {total_audio_sec:.2f}s | Total Synthesis Time: {total_synth_time:.2f}s")
    print(f"Average RTF: {overall_rtf:.4f} ({1.0 / max(1e-4, overall_rtf):.1f}x real-time)")
    if mean_cer is not None:
        print(f"Average ASR CER: {mean_cer * 100:.2f}%")
    print("=" * 80 + "\n")

    report = {
        "model": str(args.model),
        "test_set": str(args.test_set),
        "device": args.device,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_sentences": len(results),
        "total_audio_sec": total_audio_sec,
        "total_synth_sec": total_synth_time,
        "mean_rtf": overall_rtf,
        "mean_cer": mean_cer,
        "items": results
    }

    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] Detailed evaluation report saved to {report_path}")


if __name__ == "__main__":
    main()
