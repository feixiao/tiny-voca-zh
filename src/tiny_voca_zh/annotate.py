"""Annotate Chinese texts with phonetic tokens, tones, stress and acoustic forced durations."""

import argparse
import json
from pathlib import Path
import torch

from .align import align_audio_durations, quality_probe
from .config import Config
from .data import append, atomic_json
from .text import frontend_fingerprint, phonemize


def distribute_durations(tokens: list[int], target_frames: int) -> list[int]:
    """Fallback duration allocation if audio waveform is unavailable."""
    n = len(tokens)
    if n == 0:
        return []
    base = target_frames // n
    remainder = target_frames % n
    durations = [base] * n
    for i in range(remainder):
        durations[i] += 1
    return durations


def main():
    parser = argparse.ArgumentParser(description="Annotate texts with Chinese phonemes and durations")
    parser.add_argument("--features", type=Path, required=True, help="Path to prepared features folder")
    parser.add_argument("--transcripts", type=Path, required=True, help="Path to chinese_sentences.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Output annotations directory")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--strict-qc", action="store_true", help="Reject samples failing quality probe")
    args = parser.parse_args()

    cfg = Config()
    args.output.mkdir(parents=True, exist_ok=True)
    out_manifest = args.output / f"{args.split}.jsonl"
    rejected_manifest = args.output / f"{args.split}.rejected.jsonl"

    # Load texts and splits
    texts = {}
    splits = {}
    with args.transcripts.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                texts[item["id"]] = item["text"]
                if "split" in item:
                    splits[item["id"]] = item["split"]
    # Load features
    feat_manifest = args.features / "features.jsonl"
    rows = []
    with feat_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    # Initialize Faster-Whisper ASR
    asr = None
    try:
        from faster_whisper import WhisperModel
        print("[INFO] Initializing Faster-Whisper ASR for phoneme duration forced alignment...")
        asr = WhisperModel("base", device="cpu", compute_type="int8")
    except Exception as e:
        print(f"[WARNING] Faster-Whisper not available for alignment ({e}), using fallback weighting.")

    accepted = 0
    rejected = 0
    with out_manifest.open("w", encoding="utf-8") as stream, \
         rejected_manifest.open("w", encoding="utf-8") as rej_stream:
        for row in rows:
            uid = row["id"]
            text = texts.get(uid) or texts.get(uid.rsplit("_", 1)[0])
            if not text:
                continue
            split_val = splits.get(uid) or splits.get(uid.rsplit("_", 1)[0], "train")
            if args.split and args.split != "all" and split_val != args.split:
                continue
            try:
                p = phonemize(text)
                feat_path = args.features / row["path"]
                wave = None
                prosody = None
                if feat_path.exists():
                    try:
                        feat_data = torch.load(feat_path, map_location="cpu", weights_only=True)
                        w = feat_data.get("wave")
                        if w is not None:
                            wave = w.numpy()
                        pr = feat_data.get("prosody")
                        if pr is not None:
                            prosody = pr.numpy()
                    except Exception:
                        pass

                if wave is not None:
                    durations = align_audio_durations(
                        wave,
                        cfg.sample_rate,
                        cfg.hop,
                        list(p.tokens),
                        text,
                        asr_model=asr,
                        prosody=prosody
                    )
                else:
                    durations = distribute_durations(list(p.ids), row["frames"])

                qc = quality_probe(durations, list(p.tokens), prosody=prosody)

                record = {
                    "id": uid,
                    "path": row["path"],
                    "frames": row["frames"],
                    "speaker": row["speaker"],
                    "tokens": list(p.ids),
                    "tokens_text": list(p.tokens),
                    "stress": list(p.stress),
                    "tones": list(p.tones),
                    "durations": durations,
                    "frontend": frontend_fingerprint(),
                    "acoustic": row["acoustic"],
                    "qc": {
                        "passed": qc.passed,
                        "one_frame_fraction": qc.one_frame_fraction,
                        "voicing_flip_accuracy": qc.voicing_flip_accuracy,
                        "eos_ratio": qc.eos_ratio,
                        "reason": qc.reason
                    }
                }

                if args.strict_qc and not qc.passed:
                    append(rej_stream, record)
                    rejected += 1
                else:
                    append(stream, record)
                    accepted += 1
            except Exception as e:
                print(f"Error annotating {uid}: {e}")

    atomic_json(args.output / "annotations.json", {
        "complete": True,
        "accepted": accepted,
        "rejected": rejected,
        "fingerprint": frontend_fingerprint(),
        "acoustic_root": str(args.features.resolve()),
    })
    print(f"Finished annotation: {accepted} accepted, {rejected} rejected -> {out_manifest}")


if __name__ == "__main__":
    main()
