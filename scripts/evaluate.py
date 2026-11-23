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

from tiny_voca_zh.asr import compute_cer, load_asr, transcribe_asr
from tiny_voca_zh.config import Config
from tiny_voca_zh.infer import speak_text, load_model, VOICE_ALIASES
from tiny_voca_zh.tn import normalize_text
DEFAULT_GOLDEN_SENTENCES = [
    {"id": "golden_001", "speaker": "F1", "category": "daily_greeting", "text": "你好，欢迎使用汉语超轻量级语音合成系统。"},
    {"id": "golden_002", "speaker": "M1", "category": "daily_greeting", "text": "早上好！请问今天下午两点半的跨国视频会议准备得怎么样了？"},
    {"id": "golden_003", "speaker": "F1", "category": "number_and_currency", "text": "这件商品原价是999元，今天限时打折只需要128元5角。"},
    {"id": "golden_004", "speaker": "M1", "category": "date_and_percentage", "text": "截至2026年11月，公司的年营业额增长了百分之38点5。"},
    {"id": "golden_005", "speaker": "F1", "category": "tone_sandhi_33", "text": "我们一定要保持良好的心态，彼此理解，互相鼓励。"},
    {"id": "golden_006", "speaker": "M1", "category": "tone_sandhi_yi_bu", "text": "不是所有的事情都能一下子做完，一步一步来，一定会成功。"},
    {"id": "golden_007", "speaker": "F1", "category": "minimal_pairs_z_zh", "text": "四是四十是十，十四是十四，四十是四十，不要把四十说成十四。"},
    {"id": "golden_008", "speaker": "M1", "category": "minimal_pairs_n_l", "text": "蓝蓝的天空下有一头欢快的花斑奶牛正在悠闲地吃青草。"},
    {"id": "golden_009", "speaker": "F1", "category": "technical_ai", "text": "超轻量级语音合成系统可以在现代网页浏览器中以超低延迟实时运行。"},
    {"id": "golden_010", "speaker": "M1", "category": "prose_and_poetry", "text": "海纳百川，有容乃大；壁立千仞，无欲则刚。千里之行，始于足下。"},
    {"id": "golden_011", "speaker": "F2", "category": "mature_female_yujie", "text": "只要你坚持心中的信念，就没有什么困难能够阻挡你前行的脚步。"},
    {"id": "golden_012", "speaker": "F3", "category": "young_girl_shaonv", "text": "今天的天气真好呀，阳光明媚，微风轻拂，我们一起去公园散步吧！"},
]


def main():
    parser = argparse.ArgumentParser(description="Evaluate tiny-voca-zh model on golden test set")
    parser.add_argument("--model", type=Path, default=Path("weights/tiny-voca-zh.pt"), help="Path to checkpoint (.pt)")
    parser.add_argument("--test-set", type=Path, default=Path("data/golden_test_set.jsonl"), help="Path to golden test set")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/evaluation_results"), help="Directory for output wavs and report")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (cpu, mps)")
    parser.add_argument("--no-asr", action="store_true", help="Skip ASR CER evaluation")
    parser.add_argument("--voice", type=str, default=None, help="Filter test sentences by voice (e.g. F1, M1, F2, F3)")
    parser.add_argument("--override-voice", action="store_true", help="Force all test sentences to synthesize using specified --voice")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test sentences to evaluate")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.output_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading model from {args.model} on {args.device}...")
    model = load_model(args.model, device=args.device)
    cfg = model.config

    # Load test sentences
    sentences = []
    if args.test_set.exists():
        with args.test_set.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sentences.append(json.loads(line))
        print(f"[INFO] Loaded {len(sentences)} test sentences from {args.test_set}.")
    else:
        sentences = list(DEFAULT_GOLDEN_SENTENCES)
        print(f"[INFO] {args.test_set} not found; using built-in {len(sentences)} golden test sentences.")

    if args.voice:
        v_target = args.voice.strip().upper()
        canonical_target = VOICE_ALIASES.get(v_target, v_target)
        if args.override_voice:
            sentences = [{**item, "speaker": canonical_target} for item in sentences]
        else:
            sentences = [
                item for item in sentences
                if VOICE_ALIASES.get(item.get("speaker", "F1").strip().upper(), item.get("speaker", "F1").strip().upper()) == canonical_target
            ]
            if not sentences:
                print(f"[WARNING] No test sentences found matching voice {args.voice!r}.")

    if args.limit and args.limit > 0:
        sentences = sentences[:args.limit]

    # Load ASR model if requested
    asr_model = None
    if not args.no_asr:
        try:
            asr_model = load_asr(backend="auto", device="cpu")
            print(f"[INFO] Initialized {asr_model.model_name} for prompt-free ASR CER verification...")
        except Exception as e:
            print(f"[WARNING] Unified ASR unavailable ({e}), skipping ASR evaluation.")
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
        wave, _ = speak_text(model, text, voice=speaker)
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
                asr_res = transcribe_asr(asr_model, audio_np, sample_rate=cfg.sample_rate)
                asr_transcript = asr_res.text
                cer = compute_cer(text, asr_transcript)
            except Exception:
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
    mean_cer_by_speaker = {}
    for spk in sorted({r["speaker"] for r in results}):
        spk_cers = [r["cer"] for r in results if r["speaker"] == spk and r["cer"] is not None]
        if spk_cers:
            mean_cer_by_speaker[spk] = float(np.mean(spk_cers))

    print("=" * 80)
    print(f"Total Sentences: {len(results)}")
    print(f"Total Audio Duration: {total_audio_sec:.2f}s | Total Synthesis Time: {total_synth_time:.2f}s")
    print(f"Average RTF: {overall_rtf:.4f} ({1.0 / max(1e-4, overall_rtf):.1f}x real-time)")
    if mean_cer is not None:
        spk_str = ", ".join(f"{k}: {v * 100:.2f}%" for k, v in mean_cer_by_speaker.items())
        print(f"Average ASR CER: {mean_cer * 100:.2f}% ({spk_str})")
    print("=" * 80 + "\n")

    report = {
        "model": str(args.model),
        "test_set": str(args.test_set),
        "asr_backend": asr_model.model_name if asr_model is not None else None,
        "device": args.device,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_sentences": len(results),
        "total_audio_sec": total_audio_sec,
        "total_synth_sec": total_synth_time,
        "mean_rtf": overall_rtf,
        "mean_cer": mean_cer,
        "mean_cer_by_speaker": mean_cer_by_speaker,
        "items": results
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] Detailed evaluation report saved to {report_path}")


if __name__ == "__main__":
    main()
