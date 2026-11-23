"""Annotate Chinese texts with phonetic tokens, tones, stress and acoustic forced durations."""
import argparse
import hashlib
import json
from pathlib import Path
import torch

from .align import align_audio_durations, quality_probe
from .config import Config
from .data import append, atomic_json
from .infer import canonical_speaker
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


def base_text_id(uid: str) -> str:
    """Strip trailing speaker suffix (_F1/_M1/_F2/_F3/_M2) so paired voices share splits."""
    for suffix in ("_F1", "_M1", "_F2", "_F3", "_M2"):
        if uid.endswith(suffix):
            return uid[: -len(suffix)]
    return uid


def _assign_text_splits(rows: list[dict], transcript_splits: dict[str, str]) -> dict[str, str]:
    """Assign deterministic train/validation/test split keyed by base_text_id."""
    assigned: dict[str, str] = {}
    for row in rows:
        uid = row["id"]
        tid = base_text_id(uid)
        if tid in assigned:
            continue
        split_val = transcript_splits.get(uid) or transcript_splits.get(tid)
        if split_val not in ("train", "validation", "test"):
            bucket = int(hashlib.sha256(tid.encode("utf-8")).hexdigest()[:8], 16) % 20
            split_val = "train" if bucket < 18 else ("validation" if bucket == 18 else "test")
        assigned[tid] = split_val
    return assigned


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

    text_splits = _assign_text_splits(rows, splits)
    target_splits = ("train", "validation", "test") if args.split == "all" else (args.split,)

    # Initialize unified prompt-free ASR (Paraformer-zh preferred) for phoneme alignment
    asr = None
    try:
        from .asr import load_asr
        print("[INFO] Initializing unified prompt-free ASR (Paraformer-zh) for phoneme forced alignment...")
        align_dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        asr = load_asr(backend="paraformer", device=align_dev)
    except Exception as e:
        print(f"[WARNING] ASR not available for alignment ({e}), using energy/fallback weighting.")
    cached_ann = {}
    cached_rejected = {}
    current_fp = frontend_fingerprint()
    for sp in target_splits:
        acc_path = args.output / f"{sp}.jsonl"
        rej_path = args.output / f"{sp}.rejected.jsonl"
        if acc_path.exists():
            with acc_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                        if item.get("frontend") == current_fp:
                            cached_ann[item["id"]] = (sp, item)
                    except Exception:
                        pass
        if rej_path.exists():
            with rej_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                        if item.get("frontend") == current_fp:
                            cached_rejected[item["id"]] = (sp, item)
                    except Exception:
                        pass
    if cached_ann or cached_rejected:
        print(f"[INFO] Reusing {len(cached_ann)} existing annotations ({len(cached_rejected)} rejected) with matching fingerprints.")

    counts = {sp: {"accepted": 0, "rejected": 0} for sp in target_splits}
    streams = {
        sp: (
            (args.output / f"{sp}.jsonl").open("w", encoding="utf-8"),
            (args.output / f"{sp}.rejected.jsonl").open("w", encoding="utf-8"),
        )
        for sp in target_splits
    }
    processed = 0
    try:
        for row in rows:
            uid = row["id"]
            processed += 1
            if processed % 100 == 0:
                print(f"[annotate] {processed}/{len(rows)} processed...")
            tid = base_text_id(uid)
            text = texts.get(uid) or texts.get(tid)
            if not text:
                continue
            split_val = text_splits.get(tid, "train")
            if args.split != "all" and split_val != args.split:
                continue
            if split_val not in streams:
                continue
            stream, rej_stream = streams[split_val]
            if uid in cached_ann:
                cached_sp, record = cached_ann[uid]
                if cached_sp == split_val and record.get("acoustic") == row.get("acoustic"):
                    append(stream, record)
                    counts[split_val]["accepted"] += 1
                    continue
            if uid in cached_rejected:
                cached_sp, record = cached_rejected[uid]
                if cached_sp == split_val and record.get("acoustic") == row.get("acoustic"):
                    append(rej_stream, record)
                    counts[split_val]["rejected"] += 1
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
                    "text": text,
                    "path": row["path"],
                    "frames": row["frames"],
                    "speaker": canonical_speaker(row.get("speaker", "F1")),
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
                    counts[split_val]["rejected"] += 1
                else:
                    append(stream, record)
                    counts[split_val]["accepted"] += 1
            except Exception as e:
                print(f"Error annotating {uid}: {e}")
    finally:
        for acc_s, rej_s in streams.values():
            acc_s.close()
            rej_s.close()

    total_accepted = sum(v["accepted"] for v in counts.values())
    total_rejected = sum(v["rejected"] for v in counts.values())
    atomic_json(args.output / "annotations.json", {
        "complete": True,
        "accepted": total_accepted,
        "rejected": total_rejected,
        "splits": counts,
        "fingerprint": frontend_fingerprint(),
        "acoustic_root": str(args.features.resolve()),
    })
    print(f"Finished annotation: {total_accepted} accepted, {total_rejected} rejected -> {args.output} ({counts})")


if __name__ == "__main__":
    main()
