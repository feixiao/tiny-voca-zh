"""Generate Chinese speech training recordings with the Qwen-TTS teacher model.

Follows the tiny-voca teacher generation recipe:
1. Qwen3-TTS 1.7B Base (Qwen/Qwen3-TTS-12Hz-1.7B-Base) voice cloning from reference audio clips.
2. Batched generation at 24 kHz.
3. ASR screening (Whisper / FunASR) with CER (Character Error Rate) threshold <= 10%.
4. Peak amplitude normalization to 0.95.
5. Resumable execution with SQLite state tracking.
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import sqlite3
import time
import numpy as np
import soundfile as sf
import torch

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
BATCH = 8


def normalize_chinese_text(text: str) -> str:
    """Normalize text for Character Error Rate comparison."""
    import re
    import zhconv
    from tiny_voca_zh.tn import normalize_text
    norm = normalize_text(text)
    # Convert Traditional Chinese to Simplified Chinese
    norm = zhconv.convert(norm, "zh-cn")
    # Remove all punctuation and whitespace
    return re.sub(r'[^\w\u4e00-\u9fff]', '', norm)


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Levenshtein Character Error Rate (CER)."""
    r = list(normalize_chinese_text(reference))
    h = list(normalize_chinese_text(hypothesis))
    if not r:
        return 0.0 if not h else 1.0

    n, m = len(r), len(h)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost # substitution
            )
    return dp[n][m] / len(r)


def main():
    parser = argparse.ArgumentParser(description="Generate Chinese speech dataset with Qwen-TTS")
    parser.add_argument("--scripts", type=Path, required=True, help="Input sentences JSONL (id, text)")
    parser.add_argument("--root", type=Path, required=True, help="Output root directory")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HuggingFace model ID for Qwen3-TTS")
    parser.add_argument("--references", type=Path, default=None, help="Directory containing F1.wav, M1.wav")
    parser.add_argument("--limit", type=int, default=None, help="Max scripts to process")
    parser.add_argument("--cer-threshold", type=float, default=0.05, help="Maximum allowed Character Error Rate (default: 0.05)")
    device_default = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--device", type=str, default=device_default)
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for audio generation (default: 8)")
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--speaker-f1", type=str, default="serena", help="Qwen3-TTS speaker for F1 (default: serena)")
    parser.add_argument("--speaker-m1", type=str, default="uncle_fu", help="Qwen3-TTS speaker for M1 (default: uncle_fu)")
    args = parser.parse_args()

    audio_dir = args.root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.root / "manifest.jsonl"

    db = sqlite3.connect(args.root / "state.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS clips(id TEXT PRIMARY KEY, status TEXT, attempts INTEGER, payload TEXT)")
    db.commit()

    rows = [json.loads(line) for line in args.scripts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[:args.limit]

    # Two voices: F1 (female) and M1 (male)
    voices = ("F1", "M1")
    jobs = [{"id": f"{row['id']}_{v}", "voice": v, "row": row} for row in rows for v in voices]

    print(f"Total jobs to process: {len(jobs)} ({len(rows)} texts x {len(voices)} voices)")

    # Check backend
    use_qwen = False
    try:
        from qwen_tts import Qwen3TTSModel
        use_qwen = True
        model_target = args.model
        ms_cache = Path.home() / ".cache/modelscope/models/Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice/snapshots/master"
        if not Path(model_target).exists() and ms_cache.exists():
            print(f"[INFO] Using local ModelScope snapshot: {ms_cache}")
            model_target = str(ms_cache)
        print(f"[INFO] Using Qwen3-TTS model: {model_target} on {args.device}")
        model = Qwen3TTSModel.from_pretrained(
            model_target,
            device_map=args.device,
            dtype=torch.float32,
        )
    except Exception as e:
        print(f"[ERROR] Failed to initialize Qwen3-TTS: {e}")
        raise RuntimeError(f"Qwen3-TTS is required for generating teacher audio: {e}")

    # ASR model for screening
    asr = None
    try:
        from faster_whisper import WhisperModel
        print("[INFO] Loaded Faster-Whisper for Chinese ASR screening")
        asr = WhisperModel("base", device="cpu", compute_type="int8")
    except Exception as e:
        print(f"[INFO] Faster-Whisper not available for screening ({e}), will skip ASR thresholding.")

    # Filter pending jobs
    pending_jobs = []
    for job in jobs:
        clip_id = job["id"]
        out_audio = audio_dir / f"{clip_id}.wav"
        cur = db.execute("SELECT status FROM clips WHERE id=?", (clip_id,))
        res = cur.fetchone()
        if not (res and res[0] == "accepted" and out_audio.exists()):
            pending_jobs.append(job)

    print(f"Pending jobs to generate: {len(pending_jobs)} / {len(jobs)}")

    accepted_count = 0
    batch_size = args.batch_size
    with manifest_path.open("a", encoding="utf-8") as manifest_file:
        for b_idx in range(0, len(pending_jobs), batch_size):
            batch = pending_jobs[b_idx : b_idx + batch_size]
            from tiny_voca_zh.tn import normalize_numbers
            import zhconv
            batch_texts = [normalize_numbers(zhconv.convert(j["row"]["text"], "zh-cn")) for j in batch]
            batch_speakers = [args.speaker_f1 if j["voice"] == "F1" else args.speaker_m1 for j in batch]

            try:
                waves, rate = model.generate_custom_voice(
                    text=batch_texts,
                    speaker=batch_speakers,
                    language="chinese"
                )
            except Exception as e:
                print(f"[ERROR] Batch generation failed: {e}")
                continue

            for job, raw_wave in zip(batch, waves):
                clip_id = job["id"]
                row = job["row"]
                text = row["text"]
                voice = job["voice"]
                out_audio = audio_dir / f"{clip_id}.wav"

                wave = np.asarray(raw_wave, dtype=np.float32)
                duration = len(wave) / rate
                peak = float(np.max(np.abs(wave))) if len(wave) else 0.0
                rms = float(np.sqrt(np.mean(wave ** 2))) if len(wave) else 0.0

                # Level 2: Acoustic screening
                reasons = []
                if duration < 0.5 or duration > 35:
                    reasons.append("duration_out_of_range")
                if peak < 1e-4:
                    reasons.append("silent_audio")
                if peak >= 0.999:
                    reasons.append("clipping_distortion")
                if rms < 0.005:
                    reasons.append("low_snr_energy")

                # Level 1: ASR CER screening
                cer = 0.0
                if asr and not reasons:
                    try:
                        import scipy.signal
                        from tiny_voca_zh.tn import normalize_text
                        norm_text = normalize_text(text)
                        wave_16k = scipy.signal.resample(wave, int(len(wave) * 16000 / rate)).astype(np.float32)
                        segments, _ = asr.transcribe(
                            wave_16k, language="zh", beam_size=3,
                            initial_prompt=norm_text
                        )
                        transcript = "".join(s.text for s in segments)
                        cer = character_error_rate(norm_text, transcript)
                        if cer > args.cer_threshold:
                            reasons.append(f"asr_cer_too_high_{cer:.2f}")
                    except Exception as e:
                        reasons.append(f"asr_eval_error_{e}")
                elif not asr and not reasons:
                    reasons.append("unscreened_asr_unavailable")

                status = "accepted" if not reasons else "rejected"
                if status == "accepted" and peak > 0:
                    # Peak normalize to 0.95
                    norm_wave = wave * (0.95 / peak)
                    sf.write(str(out_audio), norm_wave, rate)
                    accepted_count += 1

                    record = {
                        "id": clip_id,
                        "text": text,
                        "speaker": voice,
                        "split": row.get("split", "train"),
                        "audio": f"audio/{clip_id}.wav",
                        "duration": round(duration, 2),
                        "cer": cer,
                        "teacher_model": args.model,
                    }
                    manifest_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    manifest_file.flush()

                db.execute("INSERT OR REPLACE INTO clips(id, status, attempts, payload) VALUES(?,?,?,?)",
                           (clip_id, status, 1, json.dumps({"cer": cer, "reasons": reasons, "transcript": transcript if asr else None, "teacher_model": args.model})))
                db.commit()
            done_so_far = min(b_idx + len(batch), len(pending_jobs))
            print(f"[{done_so_far}/{len(pending_jobs)}] Generated batch. Accepted in this run: {accepted_count}")

    print(f"Generation complete. Total accepted clips: {accepted_count} -> {manifest_path}")


if __name__ == "__main__":
    main()
