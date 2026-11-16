"""Annotation layer for tiny-voca-zh: Chinese phonemization and duration validation."""

import argparse
import hashlib
import json
from pathlib import Path
import torch

from .config import Config
from .journal import append, atomic_json
from .text import PHONE_IDS, SYMBOL_TO_ID, frontend_fingerprint, phonemize


def distribute_durations(token_ids: list[int], total_frames: int) -> list[int]:
    """Distribute total_frames across tokens so that phonemes get >= 1 frame
    and the sum strictly equals total_frames."""
    n = len(token_ids)
    if n == 0 or total_frames < n:
        raise ValueError(f"cannot fit {n} tokens into {total_frames} frames")

    # Non-phoneme tokens (e.g. bos, eos, sp, punctuation) might have 0 or 1 frame
    weights = [2.0 if tid in PHONE_IDS else 0.5 for tid in token_ids]
    total_weight = sum(weights)

    durations = [max(1 if tid in PHONE_IDS else 0, int(w * total_frames / total_weight)) for tid, w in zip(token_ids, weights)]
    current_sum = sum(durations)
    diff = total_frames - current_sum

    # Adjust diff on phoneme tokens
    idx = 0
    step = 1 if diff > 0 else -1
    while diff != 0:
        if token_ids[idx] in PHONE_IDS:
            if step > 0 or durations[idx] > 1:
                durations[idx] += step
                diff -= step
        idx = (idx + 1) % n

    assert sum(durations) == total_frames
    return durations


def main():
    parser = argparse.ArgumentParser(description="Annotate texts with Chinese phonemes and durations")
    parser.add_argument("--features", type=Path, required=True, help="Features directory from prepare.py")
    parser.add_argument("--transcripts", type=Path, required=True, help="JSONL with {id, text}")
    parser.add_argument("--output", type=Path, required=True, help="Output annotations directory")
    parser.add_argument("--split", type=str, default="train")
    args = parser.parse_args()

    cfg = Config()
    args.output.mkdir(parents=True, exist_ok=True)
    out_manifest = args.output / f"{args.split}.jsonl"

    # Load texts
    texts = {}
    with args.transcripts.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                texts[item["id"]] = item["text"]

    # Load features
    feat_manifest = args.features / "features.jsonl"
    rows = []
    with feat_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    # Initialize ASR model for phonetic forced alignment
    from .align import align_audio_durations
    asr = None
    try:
        from faster_whisper import WhisperModel
        print("[INFO] Initializing Faster-Whisper ASR for phoneme duration forced alignment...")
        asr = WhisperModel("tiny", device="cpu", compute_type="int8")
    except Exception as e:
        print(f"[WARNING] Faster-Whisper not available for alignment ({e}), using phonetic ratio weighting.")

    accepted = 0
    with out_manifest.open("w", encoding="utf-8") as stream:
        for row in rows:
            uid = row["id"]
            if uid not in texts:
                continue
            text = texts[uid]
            try:
                p = phonemize(text)
                feat_path = args.features / row["path"]
                wave = None
                if feat_path.exists():
                    try:
                        feat_data = torch.load(feat_path, map_location="cpu", weights_only=True)
                        wave = feat_data.get("wave")
                        if wave is not None:
                            wave = wave.numpy()
                    except Exception:
                        pass

                if wave is not None:
                    durations = align_audio_durations(wave, cfg.sample_rate, cfg.hop, list(p.tokens), text, asr_model=asr)
                else:
                    durations = distribute_durations(list(p.ids), row["frames"])

                record = {
                    "id": uid,
                    "path": row["path"],
                    "frames": row["frames"],
                    "speaker": row["speaker"],
                    "tokens": list(p.ids),
                    "stress": list(p.stress),
                    "tones": list(p.tones),
                    "durations": durations,
                    "frontend": frontend_fingerprint(),
                    "acoustic": row["acoustic"],
                }
                append(stream, record)
                accepted += 1
            except Exception as e:
                print(f"Error annotating {uid}: {e}")

    atomic_json(args.output / "annotations.json", {
        "complete": True,
        "accepted": accepted,
        "fingerprint": frontend_fingerprint(),
        "acoustic_root": str(args.features.resolve()),
    })
    print(f"Annotated {accepted} rows -> {out_manifest}")


if __name__ == "__main__":
    main()
