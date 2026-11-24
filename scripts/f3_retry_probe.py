"""Probe stochastic recovery rate of ASR-rejected teacher clips via re-attempts.

The 16k pipeline generates each clip once (`--max-attempts 1`); rejected clips
are never retried. This probe re-runs a digit-count-stratified sample of
rejected clips (F3 primary, plus F2/F1/M1) with the *same* Qwen3-TTS speaker
up to N passes, screening each attempt with the identical
`_screen_single_clip` logic from `generate_audio_qwen.py` (imported from file,
never copied).

Runs on a separate CPU process and opens the pipeline's state DB read-only, so
the live MPS pipeline is undisturbed. Writes only a results JSON to --out-root;
no audio is written.
"""

import argparse
import importlib.util
import json
import re
import sqlite3
import statistics
import time
from collections import Counter
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


def load_screen_fn(repo_root: Path):
    """Import the exact screening function used by the live pipeline."""
    path = repo_root / "scripts" / "generate_audio_qwen.py"
    spec = importlib.util.spec_from_file_location("gen_qwen_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._screen_single_clip


def digit_stratum(text: str) -> str:
    d = len(re.findall(r"\d", text))
    return "0" if d == 0 else ("1-2" if d <= 2 else ">=3")


def load_screen_fn_and_deps(repo_root: Path):
    return load_screen_fn(repo_root)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--main-db", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--cer-threshold", type=float, default=0.05)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-f3", type=int, default=150)
    ap.add_argument("--n-f2", type=int, default=20)
    ap.add_argument("--n-f1", type=int, default=50)
    ap.add_argument("--n-m1", type=int, default=50)
    ap.add_argument("--speakers", type=str, default="F1:serena,M1:uncle_fu,F2:vivian,F3:ono_anna")
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--smoke", type=int, default=0, help="Only process the first N clips, 1 attempt (speed calibration)")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(8)  # good citizen: pipeline ASR keeps the other cores

    repo_root = Path(__file__).resolve().parent.parent
    screen_clip = load_screen_fn_and_deps(repo_root)

    args.out_root.mkdir(parents=True, exist_ok=True)

    rows = {}
    for line in args.corpus.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r

    db = sqlite3.connect(f"file:{args.main_db}?mode=ro", uri=True)

    per_voice = {"F1": args.n_f1, "M1": args.n_m1, "F2": args.n_f2, "F3": args.n_f3}
    speaker_map = dict(kv.split(":") for kv in args.speakers.split(","))

    import random
    rng = random.Random(args.seed)
    jobs = []
    for voice, n in per_voice.items():
        if n <= 0:
            continue
        rej = db.execute(
            "SELECT id, payload FROM clips WHERE status='rejected' AND id LIKE ?",
            (f"%_{voice}",),
        ).fetchall()
        by_stratum = {}
        for cid, payload in rej:
            rid = cid.rsplit("_", 1)[0]
            text = rows.get(rid, {}).get("text", "")
            by_stratum.setdefault(digit_stratum(text), []).append(cid)
        # balanced stratified sample
        strata = sorted(by_stratum)
        per_stratum = max(1, n // len(strata))
        picked = []
        for s in strata:
            pool = by_stratum[s]
            picked.extend(rng.sample(pool, min(per_stratum, len(pool))))
        for cid in picked[:n]:
            jobs.append({
                "id": cid,
                "voice": voice,
                "row": rows[cid.rsplit("_", 1)[0]],
                "stratum": digit_stratum(rows[cid.rsplit("_", 1)[0]]["text"]),
                "initial_cer": json.loads(payload).get("cer"),
                "results": [],
            })
    db.close()

    if args.smoke:
        jobs = jobs[: args.smoke]
        args.attempts = 1
    print(f"Probe: {len(jobs)} clips, up to {args.attempts} attempts, device={args.device}")
    counts = Counter((j["voice"], j["stratum"]) for j in jobs)
    for (v, s), c in sorted(counts.items()):
        print(f"  {v} {s}: {c}")

    import os
    from qwen_tts import Qwen3TTSModel
    ms_cache = Path.home() / ".cache/modelscope/models/Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice/snapshots/master"
    model_target = str(ms_cache) if Path(ms_cache).exists() and not Path(args.model).exists() else args.model
    print(f"[INFO] Loading Qwen3-TTS {model_target} on {args.device} ...")
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(model_target, device_map=args.device, dtype=torch.float32)
    print(f"[INFO] Model loaded in {time.time() - t0:.0f}s")

    supported = model.get_supported_speakers() if hasattr(model, "get_supported_speakers") else None
    if supported:
        for k, v in list(speaker_map.items()):
            if v == "mia" and "mia" not in supported and "ono_anna" in supported:
                speaker_map[k] = "ono_anna"

    from tiny_voca_zh.asr import load_asr
    asr = load_asr(backend="auto", device="cpu")
    print(f"[INFO] Loaded {asr.model_name} for screening")

    from tiny_voca_zh.tn import normalize_numbers
    import zhconv

    pending = list(jobs)
    for attempt in range(1, args.attempts + 1):
        if not pending:
            break
        print(f"\n=== Attempt {attempt}: {len(pending)} clips outstanding ===")
        t0 = time.time()
        still = []
        for b in range(0, len(pending), args.batch_size):
            batch = pending[b : b + args.batch_size]
            batch_texts = [normalize_numbers(zhconv.convert(j["row"]["text"], "zh-cn")) for j in batch]
            batch_speakers = [speaker_map[j["voice"]] for j in batch]
            try:
                waves, rate = model.generate_custom_voice(text=batch_texts, speaker=batch_speakers, language="chinese")
            except Exception as e:
                print(f"[ERROR] Batch generation failed: {e}")
                still.extend(batch)
                continue
            for job, wave in zip(batch, waves):
                item = screen_clip(job, wave, rate, asr, args.cer_threshold)
                rec = {
                    "attempt": attempt,
                    "status": item["status"],
                    "cer": round(item["cer"], 4) if item["cer"] is not None else None,
                    "duration": round(item["duration"], 2),
                    "reasons": item["reasons"],
                    "transcript": (item["transcript"] or "")[:80],
                }
                job["results"].append(rec)
                if item["status"] != "accepted":
                    still.append(job)
            print(f"  batch {b // args.batch_size + 1}/{(len(pending) - 1) // args.batch_size + 1} done ({time.time() - t0:.0f}s elapsed, {len(still)} still rejected)")
        pending = still

    # ---- report ----
    print("\n" + "=" * 70)
    report = {"attempts": args.attempts, "device": args.device, "cer_threshold": args.cer_threshold, "seed": args.seed, "voices": {}}
    for voice in sorted(per_voice):
        vjobs = [j for j in jobs if j["voice"] == voice]
        if not vjobs:
            continue
        total = len(vjobs)
        # per-attempt first-acceptance counts, shown as a running cumulative
        line = [f"{voice} (n={total})"]
        rec_at = {a: 0 for a in range(1, args.attempts + 1)}
        for j in vjobs:
            for rec in j["results"]:
                if rec["status"] == "accepted":
                    rec_at[rec["attempt"]] += 1
                    break
        cum = 0
        for a in range(1, args.attempts + 1):
            cum += rec_at[a]
            line.append(f"att{a}: +{rec_at[a]} (cum {cum}/{total} = {cum / total:.1%})")
        print("  " + "  ".join(line))

        # per-stratum final recovery
        by_s = {}
        for j in vjobs:
            got = any(r["status"] == "accepted" for r in j["results"])
            by_s.setdefault(j["stratum"], [0, 0])
            by_s[j["stratum"]][0] += int(got)
            by_s[j["stratum"]][1] += 1
        sline = [f"{s}: {c[0]}/{c[1]}" for s, c in sorted(by_s.items())]
        print("    by stratum " + "  ".join(sline))

        # extrapolate to the full rejected pool of this voice (counted directly)
        db2 = sqlite3.connect(f"file:{args.main_db}?mode=ro", uri=True)
        pool = Counter()
        for cid, in db2.execute("SELECT id FROM clips WHERE status='rejected' AND id LIKE ?", (f"%_{voice}",)):
            text = rows.get(cid.rsplit("_", 1)[0], {}).get("text", "")
            pool[digit_stratum(text)] += 1
        db2.close()
        est = 0
        for s, (got, n) in by_s.items():
            if n:
                est += pool.get(s, 0) * got / n
        rate = (sum(c[0] for c in by_s.values()) / total) if total else 0.0
        print(f"    est. recoverable of {sum(pool.values())} rejected: {est:.0f} ({rate:.1%} of pool)")
        report["voices"][voice] = {
            "n": total,
            "pool_rejected": int(sum(pool.values())),
            "recovered": sum(c[0] for c in by_s.values()),
            "rate": round(rate, 4),
            "est_recoverable": round(est, 1),
            "by_stratum": {s: list(c) for s, c in sorted(by_s.items())},
        }
    print("=" * 70)

    out = args.out_root / f"probe_result_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results -> {out}")


if __name__ == "__main__":
    main()
