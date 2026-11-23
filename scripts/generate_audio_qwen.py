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
BATCH = 16


from tiny_voca_zh.asr import compute_cer as character_error_rate, load_asr, transcribe_asr
from tiny_voca_zh.infer import canonical_speaker

def _screen_single_clip(job, raw_wave, rate, asr, cer_threshold):
    clip_id = job["id"]
    row = job["row"]
    text = row["text"]
    voice = job["voice"]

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
    transcript = None
    if asr and not reasons:
        try:
            asr_res = transcribe_asr(asr, wave, sample_rate=rate)
            transcript = asr_res.text
            cer = character_error_rate(text, transcript)
            if cer > cer_threshold:
                reasons.append(f"asr_cer_too_high_{cer:.2f}")
        except Exception as e:
            reasons.append(f"asr_eval_error_{e}")
    elif not asr and not reasons:
        reasons.append("unscreened_asr_unavailable")

    status = "accepted" if not reasons else "rejected"
    return {
        "clip_id": clip_id,
        "row": row,
        "text": text,
        "voice": voice,
        "wave": wave,
        "duration": duration,
        "peak": peak,
        "status": status,
        "reasons": reasons,
        "cer": cer,
        "transcript": transcript,
    }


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
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for audio generation (default: 16)")
    parser.add_argument("--asr-workers", type=int, default=4, help="Worker threads for concurrent ASR screening (default: 4)")
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--voices", type=str, default="F1,M1,F2,F3", help="Comma-separated voices to generate (default: F1,M1,F2,F3)")
    parser.add_argument("--speaker-f1", type=str, default="serena", help="Qwen3-TTS speaker for F1 (default: serena)")
    parser.add_argument("--speaker-m1", type=str, default="uncle_fu", help="Qwen3-TTS speaker for M1 (default: uncle_fu)")
    parser.add_argument("--speaker-f2", type=str, default="vivian", help="Qwen3-TTS speaker for F2 御姐 (default: vivian)")
    parser.add_argument("--speaker-f3", type=str, default="mia", help="Qwen3-TTS speaker for F3 少女 (default: mia)")
    parser.add_argument("--max-attempts", type=int, default=1, help="Max generation attempts per clip (default: 1)")
    args = parser.parse_args()

    import logging
    logging.getLogger("qwen_tts.core.models.configuration_qwen3_tts").setLevel(logging.WARNING)
    logging.getLogger("transformers.generation.utils").setLevel(logging.WARNING)

    audio_dir = args.root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.root / "manifest.jsonl"

    db = sqlite3.connect(args.root / "state.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS clips(id TEXT PRIMARY KEY, status TEXT, attempts INTEGER, payload TEXT)")
    db.commit()

    rows = [json.loads(line) for line in args.scripts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[:args.limit]

    voices = tuple(dict.fromkeys(canonical_speaker(v) for v in args.voices.split(",") if v.strip()))
    jobs = [{"id": f"{row['id']}_{v}", "voice": v, "row": row} for row in rows for v in voices]

    print(f"Total jobs to process: {len(jobs)} ({len(rows)} texts x {len(voices)} voices)")

    # Filter pending jobs before loading heavy models
    pending_jobs = []
    for job in jobs:
        clip_id = job["id"]
        out_audio = audio_dir / f"{clip_id}.wav"
        cur = db.execute("SELECT status, attempts FROM clips WHERE id=?", (clip_id,))
        res = cur.fetchone()
        if res:
            status, attempts = res[0], res[1] or 1
            if status == "accepted" and out_audio.exists():
                continue
            if attempts >= args.max_attempts:
                continue
        pending_jobs.append(job)

    print(f"Pending jobs to generate: {len(pending_jobs)} / {len(jobs)}")
    if not pending_jobs:
        cur = db.execute("SELECT count(*) FROM clips WHERE status='accepted'")
        accepted_count = cur.fetchone()[0]
        print(f"Generation complete. Total accepted clips: {accepted_count} -> {manifest_path}")
        return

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
        asr = load_asr(backend="auto", device="cpu")
        print(f"[INFO] Loaded {asr.model_name} for prompt-free Chinese ASR screening")
    except Exception as e:
        print(f"[INFO] Unified ASR unavailable for screening ({e}), will skip ASR thresholding.")
    accepted_count = 0
    batch_size = args.batch_size
    from tiny_voca_zh.tn import normalize_numbers
    import zhconv
    speaker_map = {
        "F1": args.speaker_f1,
        "M1": args.speaker_m1,
        "F2": args.speaker_f2,
        "F3": args.speaker_f3,
    }
    supported = model.get_supported_speakers() if hasattr(model, "get_supported_speakers") else None
    if supported:
        for k, v in list(speaker_map.items()):
            if v == "mia" and "mia" not in supported and "ono_anna" in supported:
                print(f"[INFO] Model lacks 'mia', auto-routing {k} to young-girl speaker 'ono_anna'")
                speaker_map[k] = "ono_anna"
    with manifest_path.open("a", encoding="utf-8") as manifest_file:
        for b_idx in range(0, len(pending_jobs), batch_size):
            batch = pending_jobs[b_idx : b_idx + batch_size]
            batch_texts = [normalize_numbers(zhconv.convert(j["row"]["text"], "zh-cn")) for j in batch]
            batch_speakers = [speaker_map.get(j["voice"], args.speaker_f1) for j in batch]

            try:
                waves, rate = model.generate_custom_voice(
                    text=batch_texts,
                    speaker=batch_speakers,
                    language="chinese"
                )
            except Exception as e:
                print(f"[ERROR] Batch generation failed: {e}")
                continue

            if args.asr_workers > 1 and len(batch) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.asr_workers, len(batch))) as executor:
                    screened = list(executor.map(
                        lambda item: _screen_single_clip(item[0], item[1], rate, asr, args.cer_threshold),
                        zip(batch, waves)
                    ))
            else:
                screened = [
                    _screen_single_clip(job, raw_wave, rate, asr, args.cer_threshold)
                    for job, raw_wave in zip(batch, waves)
                ]

            for item in screened:
                clip_id = item["clip_id"]
                row = item["row"]
                text = item["text"]
                voice = item["voice"]
                wave = item["wave"]
                duration = item["duration"]
                peak = item["peak"]
                status = item["status"]
                reasons = item["reasons"]
                cer = item["cer"]
                transcript = item["transcript"]
                out_audio = audio_dir / f"{clip_id}.wav"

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

                cur = db.execute("SELECT attempts FROM clips WHERE id=?", (clip_id,))
                prev = cur.fetchone()
                cur_attempts = (prev[0] if prev and prev[0] else 0) + 1
                db.execute(
                    "INSERT OR REPLACE INTO clips(id, status, attempts, payload) VALUES(?,?,?,?)",
                    (clip_id, status, cur_attempts, json.dumps({
                        "cer": cer,
                        "reasons": reasons,
                        "transcript": transcript if asr else None,
                        "teacher_model": args.model
                    }))
                )
            db.commit()
            done_so_far = min(b_idx + len(batch), len(pending_jobs))
            print(f"[{done_so_far}/{len(pending_jobs)}] Generated batch. Accepted in this run: {accepted_count}")

    print(f"Generation complete. Total accepted clips: {accepted_count} -> {manifest_path}")


if __name__ == "__main__":
    main()
