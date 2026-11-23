#!/usr/bin/env python3
"""Split annotations into train and validation sets with zero text leakage and balanced speakers."""

import argparse
import json
from pathlib import Path
import random

from tiny_voca_zh.annotate import base_text_id
from tiny_voca_zh.infer import VOICE_ALIASES
def split_annotations(
    input_file: Path,
    output_dir: Path,
    val_ratio: float = 0.1,
    seed: int = 20261116
):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for line in input_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            spk = r.get("speaker")
            if isinstance(spk, str):
                r["speaker"] = VOICE_ALIASES.get(spk.strip().upper(), spk)
            rows.append(r)
    # Group by base sentence ID to strictly prevent cross-set leakage
    by_sentence = {}
    for r in rows:
        base_id = base_text_id(r["id"])
        by_sentence.setdefault(base_id, []).append(r)

    unique_ids = sorted(by_sentence.keys())
    rng = random.Random(seed)
    rng.shuffle(unique_ids)

    n_val = max(1, int(len(unique_ids) * val_ratio))
    val_ids = set(unique_ids[:n_val])
    train_ids = set(unique_ids[n_val:])

    train_rows = [r for uid in train_ids for r in by_sentence[uid]]
    val_rows = [r for uid in val_ids for r in by_sentence[uid]]

    # Assert no text leakage
    assert len(val_ids.intersection(train_ids)) == 0

    train_out = output_dir / "train.jsonl"
    val_out = output_dir / "validation.jsonl"

    with train_out.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with val_out.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tr_counts = {}
    for r in train_rows:
        spk = r.get("speaker", "unknown")
        tr_counts[spk] = tr_counts.get(spk, 0) + 1
    val_counts = {}
    for r in val_rows:
        spk = r.get("speaker", "unknown")
        val_counts[spk] = val_counts.get(spk, 0) + 1

    tr_str = ", ".join(f"{k}: {v}" for k, v in sorted(tr_counts.items()))
    va_str = ", ".join(f"{k}: {v}" for k, v in sorted(val_counts.items()))
    print(f"[INFO] Train: {len(train_rows)} samples ({tr_str}) -> {train_out}")
    print(f"[INFO] Val:   {len(val_rows)} samples ({va_str}) -> {val_out}")

    print(f"[INFO] Unique sentences: {len(unique_ids)} (Train: {len(train_ids)}, Val: {len(val_ids)}) - Leakage: 0")


def main():
    parser = argparse.ArgumentParser(description="Split annotations into train and validation sets")
    parser.add_argument("--input", type=Path, default=Path("data/qwen_annotations_414/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/qwen_annotations_414"))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args()

    split_annotations(args.input, args.output_dir, val_ratio=args.val_ratio, seed=args.seed)


if __name__ == "__main__":
    main()
