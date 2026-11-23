#!/usr/bin/env python3
"""Automated verification gates (G0-G3) for tiny-voca-zh training correctness.

Subcommands:
  rescreen              Offline prompt-free ASR rescreening of teacher manifest
  provenance            G0: Verify 1-to-1 IDs, frontend/acoustic hashes, no split leakage
  asr-floor             G0: Measure teacher ASR CER floor and step-0 random-init CER >= 0.9
  alignment             G1: Pyin-independent alignment audit (energy, vowels, sub-clause ASR)
  make-overfit-subset   G2: Sample 32 balanced (F1/M1) utterances from train.jsonl
  overfit-report        G2: Evaluate Modes A/B/C CER and training convergence on 32 utterances
  make-ablation-splits  G3: Intersect clean & dirty annotations on identical utterance IDs
  ablation-report       G3: Compare clean vs dirty alignment runs on unseen validation set
"""

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import soundfile as sf
import torch

from tiny_voca_zh.annotate import base_text_id
from tiny_voca_zh.asr import compute_cer, load_asr, transcribe_asr
from tiny_voca_zh.config import Config
from tiny_voca_zh.data import AnnotatedDataset, collate
from tiny_voca_zh.infer import limit_peak, VOICE_ALIASES
from tiny_voca_zh.model import TinyVocaZh
from tiny_voca_zh.text import CONSONANTS, PUNCTUATION, VOWELS, frontend_fingerprint, phonemize
from tiny_voca_zh.train import TrainingSystem


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_report(path: Path | None, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    print(text)


def _summarize(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(arr.max()), 4),
    }


def cmd_rescreen(args) -> int:
    rows = _read_jsonl(args.manifest)
    if args.limit:
        rows = rows[: args.limit]
    audio_root = args.audio_root or args.manifest.parent
    asr = load_asr(backend=args.asr_backend, device="cpu")

    evaluated = []
    by_spk: dict[str, list[float]] = {}
    for idx, row in enumerate(rows):
        audio_path = audio_root / row["audio"]
        if not audio_path.exists():
            cand = audio_root / Path(row["audio"]).name
            audio_path = cand if cand.exists() else audio_path
        reasons = []
        cer = 1.0
        transcript = ""
        if not audio_path.exists():
            reasons.append("missing_audio")
        else:
            wave, sr = sf.read(str(audio_path))
            if wave.ndim > 1:
                wave = wave.mean(axis=-1)
            wave = wave.astype(np.float32)
            dur = len(wave) / sr
            peak = float(np.max(np.abs(wave))) if len(wave) else 0.0
            rms = float(np.sqrt(np.mean(wave ** 2))) if len(wave) else 0.0
            if dur < 0.5 or dur > 35:
                reasons.append("duration_out_of_range")
            if peak < 1e-4:
                reasons.append("silent_audio")
            if rms < 0.005:
                reasons.append("low_snr_energy")
            if not reasons:
                res = transcribe_asr(asr, wave, sample_rate=sr)
                transcript = res.text
                cer = compute_cer(row["text"], transcript)
        spk = row.get("speaker", "F1")
        if not reasons:
            by_spk.setdefault(spk, []).append(cer)
        item = dict(row)
        item["asr_backend"] = asr.model_name
        item["transcript_recomputed"] = transcript
        item["cer_recomputed"] = round(float(cer), 4)
        item["acoustic_reasons"] = reasons
        evaluated.append(item)
        if (idx + 1) % 100 == 0:
            print(f"[rescreen] {idx + 1}/{len(rows)} processed...", file=sys.stderr)

    thresholds = {}
    for spk, vals in by_spk.items():
        p90 = float(np.percentile(vals, 90)) if vals else 0.15
        thresholds[spk] = round(args.threshold if args.threshold is not None else max(0.15, p90), 4)

    screened, rejected = [], []
    for item in evaluated:
        spk = item.get("speaker", "F1")
        thr = thresholds.get(spk, args.threshold if args.threshold is not None else 0.15)
        reasons = list(item.pop("acoustic_reasons"))
        if not reasons and item["cer_recomputed"] > thr:
            reasons.append(f"asr_cer_too_high_{item['cer_recomputed']:.3f}_gt_{thr:.3f}")
        item["cer"] = item["cer_recomputed"]
        if reasons:
            item["reject_reasons"] = reasons
            rejected.append(item)
        else:
            screened.append(item)

    _write_jsonl(args.output / "manifest.screened.jsonl", screened)
    _write_jsonl(args.output / "manifest.rejected.jsonl", rejected)
    report = {
        "gate": "G0_rescreen",
        "asr_backend": asr.model_name,
        "total": len(evaluated),
        "accepted": len(screened),
        "rejected": len(rejected),
        "thresholds": thresholds,
        "cer_by_speaker": {spk: _summarize(vals) for spk, vals in sorted(by_spk.items())},
        "passed": len(screened) > 0,
    }
    _write_report(args.output / "rescreen.json", report)
    return 0 if report["passed"] else 1


def cmd_provenance(args) -> int:
    cfg = Config()
    expected_frontend = frontend_fingerprint()
    manifest_rows = _read_jsonl(args.manifest)
    feat_rows = _read_jsonl(args.features / "features.jsonl")

    manifest_map = {r["id"]: r for r in manifest_rows}
    feat_map = {r["id"]: r for r in feat_rows}

    split_names = ("train", "validation", "test")
    ann_by_split = {sp: _read_jsonl(args.annotations / f"{sp}.jsonl") for sp in split_names}
    rej_by_split = {sp: _read_jsonl(args.annotations / f"{sp}.rejected.jsonl") for sp in split_names}

    missing_in_feat = []
    missing_in_manifest = []
    frontend_mismatches = []
    token_mismatches = []
    acoustic_mismatches = []
    wave_frame_mismatches = []

    text_ids_per_split: dict[str, set[str]] = {sp: set() for sp in split_names}
    for sp in split_names:
        for rec in ann_by_split[sp] + rej_by_split[sp]:
            text_ids_per_split[sp].add(base_text_id(rec["id"]))

        for rec in ann_by_split[sp]:
            uid = rec["id"]
            if uid not in feat_map:
                missing_in_feat.append(uid)
                continue
            if uid not in manifest_map:
                missing_in_manifest.append(uid)
                continue

            feat = feat_map[uid]
            man = manifest_map[uid]
            if rec.get("frontend") != expected_frontend:
                frontend_mismatches.append(uid)
            if list(phonemize(man["text"]).ids) != rec.get("tokens"):
                token_mismatches.append(uid)
            if rec.get("acoustic") != feat.get("acoustic") or feat.get("acoustic") != cfg.acoustic_fingerprint:
                acoustic_mismatches.append(uid)

            feat_path = args.features / feat["path"]
            if not feat_path.exists():
                missing_in_feat.append(uid)
            else:
                stored = torch.load(feat_path, map_location="cpu", weights_only=True)
                n_samples = int(stored["wave"].numel())
                frames = int(rec["frames"])
                if not ((frames - 1) * cfg.hop < n_samples <= frames * cfg.hop):
                    wave_frame_mismatches.append({"id": uid, "frames": frames, "samples": n_samples})

    overlaps = {}
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            inter = sorted(text_ids_per_split[a] & text_ids_per_split[b])
            if inter:
                overlaps[f"{a}_vs_{b}"] = inter[:10]

    val_count = len(ann_by_split["validation"])
    passed = (
        len(missing_in_feat) == 0
        and len(missing_in_manifest) == 0
        and len(frontend_mismatches) == 0
        and len(token_mismatches) == 0
        and len(acoustic_mismatches) == 0
        and len(wave_frame_mismatches) == 0
        and len(overlaps) == 0
        and val_count >= args.min_val
    )
    report = {
        "gate": "G0_provenance",
        "counts": {
            "manifest": len(manifest_rows),
            "features": len(feat_rows),
            "accepted": {sp: len(ann_by_split[sp]) for sp in split_names},
            "rejected": {sp: len(rej_by_split[sp]) for sp in split_names},
        },
        "checks": {
            "missing_in_features": len(missing_in_feat),
            "missing_in_manifest": len(missing_in_manifest),
            "frontend_mismatches": len(frontend_mismatches),
            "token_mismatches": len(token_mismatches),
            "acoustic_mismatches": len(acoustic_mismatches),
            "wave_frame_mismatches": len(wave_frame_mismatches),
            "split_text_overlaps": overlaps,
            "val_count_ge_min": val_count >= args.min_val,
            "min_val_required": args.min_val,
        },
        "passed": passed,
    }
    _write_report(args.output, report)
    return 0 if passed else 1


def _resolve_text(rec: dict, manifest_map: dict[str, dict]) -> str:
    if rec.get("text"):
        return rec["text"]
    uid = rec["id"]
    if uid in manifest_map:
        return manifest_map[uid]["text"]
    tid = base_text_id(uid)
    if tid in manifest_map:
        return manifest_map[tid]["text"]
    raise KeyError(f"Transcript text not found for {uid!r}")


def cmd_asr_floor(args) -> int:
    cfg = Config()
    rows = _read_jsonl(args.annotations)
    if args.limit:
        rows = rows[: args.limit]
    manifest_map = {r["id"]: r for r in _read_jsonl(args.manifest)} if args.manifest else {}
    asr = load_asr(backend=args.asr_backend, device="cpu")

    teacher_by_spk: dict[str, list[float]] = {}
    for rec in rows:
        text = _resolve_text(rec, manifest_map)
        stored = torch.load(args.features / rec["path"], map_location="cpu", weights_only=True)
        wave = stored["wave"].numpy().astype(np.float32)
        res = transcribe_asr(asr, wave, sample_rate=cfg.sample_rate)
        cer = compute_cer(text, res.text)
        teacher_by_spk.setdefault(rec.get("speaker", "F1"), []).append(cer)

    torch.manual_seed(args.seed)
    random_model = TinyVocaZh(cfg).eval()
    random_cers = []
    sanity_rows = rows[: min(len(rows), args.random_count)]
    for rec in sanity_rows:
        text = _resolve_text(rec, manifest_map)
        p = phonemize(text)
        spk_name = rec.get("speaker", "F1")
        spk_name = VOICE_ALIASES.get(spk_name.strip().upper(), spk_name.strip().upper())
        spk_idx = cfg.speakers.index(spk_name) if spk_name in cfg.speakers else 0
        tokens = torch.tensor([p.ids], dtype=torch.long)
        stress = torch.tensor([p.stress], dtype=torch.long)
        lengths = torch.tensor([len(p.ids)], dtype=torch.long)
        speakers = torch.tensor([spk_idx], dtype=torch.long)
        wave, wave_len, _ = random_model.synthesize(tokens, stress, lengths, speakers)
        audio = limit_peak(wave[0, : int(wave_len[0])]).numpy().astype(np.float32)
        res = transcribe_asr(asr, audio, sample_rate=cfg.sample_rate)
        random_cers.append(compute_cer(text, res.text))

    mean_teacher = {spk: float(np.mean(vals)) for spk, vals in teacher_by_spk.items()}
    mean_random = float(np.mean(random_cers)) if random_cers else 0.0
    floor_ok = bool(mean_teacher) and all(v <= args.max_floor for v in mean_teacher.values())
    random_ok = mean_random >= args.min_random_cer

    report = {
        "gate": "G0_asr_floor",
        "asr_backend": asr.model_name,
        "teacher_cer_by_speaker": {spk: _summarize(vals) for spk, vals in sorted(teacher_by_spk.items())},
        "random_init_cer": _summarize(random_cers),
        "checks": {
            "teacher_floor_le_max": floor_ok,
            "max_floor": args.max_floor,
            "random_init_ge_min": random_ok,
            "min_random_cer": args.min_random_cer,
        },
        "passed": floor_ok and random_ok,
    }
    _write_report(args.output, report)
    return 0 if report["passed"] else 1


def cmd_alignment(args) -> int:
    cfg = Config()
    punct_set = set(PUNCTUATION)
    vowel_set = set(VOWELS)
    consonant_set = set(CONSONANTS)

    acc_rows = []
    rej_counts: dict[str, dict[str, int]] = {}
    for sp in ("train", "validation", "test"):
        acc = _read_jsonl(args.annotations / f"{sp}.jsonl")
        rej = _read_jsonl(args.annotations / f"{sp}.rejected.jsonl")
        acc_rows.extend(acc)
        for r in acc:
            d = rej_counts.setdefault(r.get("speaker", "F1"), {"accepted": 0, "rejected": 0})
            d["accepted"] += 1
        for r in rej:
            d = rej_counts.setdefault(r.get("speaker", "F1"), {"accepted": 0, "rejected": 0})
            d["rejected"] += 1

    manifest_map = {r["id"]: r for r in _read_jsonl(args.manifest)} if args.manifest else {}

    # Pass 1: collect speaker median vowel durations (non-pre-punct, non-pre-eos)
    internal_vowels_by_spk: dict[str, list[int]] = {}
    punct_records = []
    consonant_total = 0
    consonant_le1 = 0
    clause_candidates = []
    f0_audit_counts: dict[str, int] = {}
    f0_audit_stats: dict[str, dict[str, int]] = {}
    f0_limit = getattr(args, "f0_limit", 60)
    max_f0_error = getattr(args, "max_f0_error", 0.10)
    win_f0 = np.hanning(2048)
    for rec in acc_rows:
        spk = rec.get("speaker", "F1")
        toks = rec["tokens_text"]
        durs = rec["durations"]
        stored = torch.load(args.features / rec["path"], map_location="cpu", weights_only=True)
        energy = stored["prosody"][:, 2].numpy()
        p30_energy = float(np.percentile(energy, 30))

        cur = 0
        internal_punct_cuts = []
        for idx, (tok, dur) in enumerate(zip(toks, durs)):
            is_internal = 0 < idx < len(toks) - 1
            if is_internal and tok in punct_set:
                if dur >= 3:
                    seg_e = float(energy[cur : cur + dur].mean())
                    punct_records.append(seg_e > p30_energy)
                internal_punct_cuts.append(cur + dur // 2)
            elif tok in vowel_set:
                nxt = toks[idx + 1] if idx + 1 < len(toks) else "<eos>"
                if nxt not in punct_set and nxt != "<eos>":
                    internal_vowels_by_spk.setdefault(spk, []).append(dur)
            elif tok in consonant_set:
                consonant_total += 1
                if dur <= 1:
                    consonant_le1 += 1
            cur += dur

        if internal_punct_cuts and len(clause_candidates) < args.clause_limit:
            clause_candidates.append((rec, stored["wave"].numpy().astype(np.float32), internal_punct_cuts))

        if f0_audit_counts.get(spk, 0) < f0_limit:
            f0_audit_counts[spk] = f0_audit_counts.get(spk, 0) + 1
            wave_f0 = stored["wave"].numpy().astype(np.float32)
            pros_f0 = stored["prosody"].numpy()
            f0_stored = cfg.pitch_reference_hz * np.exp(pros_f0[:, 0])
            voiced_stored = pros_f0[:, 1] > 0.5
            padded_wave = np.pad(wave_f0, (1024, 1024))

            cur_v = 0
            spk_stats = f0_audit_stats.setdefault(spk, {"strong": 0, "err": 0})
            for tok, dur in zip(toks, durs):
                if tok in vowel_set:
                    for fi in range(cur_v, min(cur_v + dur, len(f0_stored))):
                        seg = padded_wave[fi * cfg.hop : fi * cfg.hop + 2048] * win_f0
                        rms = float(np.sqrt(np.mean(seg**2)))
                        if rms < 0.02:
                            continue
                        ac = np.correlate(seg, seg, mode="full")
                        mid = len(ac) // 2
                        ac_norm = ac[mid:] / (ac[mid] + 1e-12)
                        lag_min = int(cfg.sample_rate / 540)
                        lag_max = int(cfg.sample_rate / 50)
                        peak_lag = lag_min + int(np.argmax(ac_norm[lag_min : lag_max + 1]))
                        if ac_norm[peak_lag] > 0.5:
                            spk_stats["strong"] += 1
                            if not voiced_stored[fi]:
                                spk_stats["err"] += 1
                            else:
                                f0_ac = cfg.sample_rate / peak_lag
                                st_diff = 12 * abs(float(np.log2(f0_stored[fi] / f0_ac)))
                                st_oct = min(st_diff, abs(st_diff - 12))
                                if st_oct > 2.0:
                                    spk_stats["err"] += 1
                cur_v += dur

    median_vowel = {spk: float(np.median(vals)) for spk, vals in internal_vowels_by_spk.items() if vals}
    vowel_total = sum(len(v) for v in internal_vowels_by_spk.values())
    vowel_outliers = 0
    for spk, vals in internal_vowels_by_spk.items():
        lim = max(4.0 * median_vowel[spk], 30.0)
        vowel_outliers += sum(1 for d in vals if d > lim)

    punct_above_p30_frac = (sum(punct_records) / len(punct_records)) if punct_records else 0.0
    vowel_outlier_frac = (vowel_outliers / vowel_total) if vowel_total else 0.0
    consonant_le1_frac = (consonant_le1 / consonant_total) if consonant_total else 0.0

    # Sub-clause re-ASR check
    asr = load_asr(backend=args.asr_backend, device="cpu")
    clause_diffs = []
    for rec, wave, cuts in clause_candidates:
        text = _resolve_text(rec, manifest_map)
        full_hyp = transcribe_asr(asr, wave, sample_rate=cfg.sample_rate).text
        full_cer = compute_cer(text, full_hyp)

        # Split text at matching punctuation boundaries
        boundaries = [0] + [c * cfg.hop for c in cuts] + [len(wave)]
        clause_hyps = []
        for s_idx, e_idx in zip(boundaries[:-1], boundaries[1:]):
            seg = wave[s_idx:e_idx]
            if len(seg) >= int(cfg.sample_rate * 0.15):
                clause_hyps.append(transcribe_asr(asr, seg, sample_rate=cfg.sample_rate).text)
        joined_clause_cer = compute_cer(text, "".join(clause_hyps))
        clause_diffs.append(joined_clause_cer - full_cer)

    mean_clause_diff = float(np.mean(clause_diffs)) if clause_diffs else 0.0

    # Speaker rejection balance
    rej_rates = {}
    for spk, c in sorted(rej_counts.items()):
        tot = c["accepted"] + c["rejected"]
        rej_rates[spk] = round(c["rejected"] / tot, 4) if tot else 0.0
    if len(rej_rates) >= 2 and max(rej_rates.values()) > 0.05:
        spk_rej_ratio = max(rej_rates.values()) / max(1e-6, min(rej_rates.values()))
    else:
        spk_rej_ratio = 1.0

    # Export human listening samples (full + syllable-marked preview)
    listen_exported = []
    if args.listen_dir is not None:
        args.listen_dir.mkdir(parents=True, exist_ok=True)
        for spk in sorted(rej_counts.keys()):
            spk_rows = [r for r in acc_rows if r.get("speaker") == spk][: args.sample_count]
            for rec in spk_rows:
                stored = torch.load(args.features / rec["path"], map_location="cpu", weights_only=True)
                wave = stored["wave"].numpy().astype(np.float32)
                sf.write(str(args.listen_dir / f"{rec['id']}_full.wav"), wave, cfg.sample_rate)
                # Write syllable-segmented timeline metadata for inspection
                slices = []
                cur = 0
                for tok, dur in zip(rec["tokens_text"], rec["durations"]):
                    slices.append({"token": tok, "start_ms": round(cur * cfg.hop * 1000 / cfg.sample_rate, 1), "end_ms": round((cur + dur) * cfg.hop * 1000 / cfg.sample_rate, 1), "frames": dur})
                    cur += dur
                (args.listen_dir / f"{rec['id']}_slices.json").write_text(
                    json.dumps({"id": rec["id"], "text": rec.get("text", ""), "slices": slices}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                listen_exported.append(rec["id"])

    f0_error_rates = {}
    for spk, s in sorted(f0_audit_stats.items()):
        f0_error_rates[spk] = round(s["err"] / s["strong"], 4) if s["strong"] else 0.0
    f0_error_ok = all(rate <= max_f0_error for rate in f0_error_rates.values()) if f0_error_rates else True

    checks = {
        "punct_above_p30_le_0.05": punct_above_p30_frac <= 0.05,
        "vowel_outlier_le_0.01": vowel_outlier_frac <= 0.01,
        "consonant_le1_le_0.05": consonant_le1_frac <= 0.05,
        "clause_cer_diff_le_0.05": mean_clause_diff <= 0.05,
        "speaker_rejection_ratio_le_2.0": spk_rej_ratio <= 2.0,
        f"f0_error_rate_le_{max_f0_error}": f0_error_ok,
    }
    report = {
        "gate": "G1_alignment",
        "asr_backend": asr.model_name,
        "samples_checked": len(acc_rows),
        "metrics": {
            "punct_count": len(punct_records),
            "punct_above_p30_frac": round(punct_above_p30_frac, 4),
            "internal_vowel_count": vowel_total,
            "vowel_median_by_speaker": {k: round(v, 2) for k, v in sorted(median_vowel.items())},
            "vowel_outlier_frac": round(vowel_outlier_frac, 4),
            "consonant_count": consonant_total,
            "consonant_le1_frac": round(consonant_le1_frac, 4),
            "clause_samples": len(clause_diffs),
            "mean_clause_cer_diff": round(mean_clause_diff, 4),
            "rejection_counts": rej_counts,
            "rejection_rates": rej_rates,
            "speaker_rejection_ratio": round(spk_rej_ratio, 3),
            "f0_audit_counts": f0_audit_counts,
            "f0_error_rates": f0_error_rates,
        },
        "listen_exported": listen_exported,
        "checks": checks,
        "passed": all(checks.values()),
    }
    _write_report(args.output, report)
    return 0 if report["passed"] else 1


def _pick_diverse_rows(cand: list[dict], count: int) -> list[dict]:
    if len(cand) <= count:
        return list(cand)
    seen_prefix: set[str] = set()
    chosen: list[dict] = []
    chosen_ids: set[str] = set()
    # Stride across the dataset to cover diverse templates first
    stride_order = [cand[int(i * len(cand) / max(1, count * 3))] for i in range(min(len(cand), count * 3))]
    for r in stride_order + cand:
        uid = r["id"]
        if uid in chosen_ids:
            continue
        pref = str(r.get("text", ""))[:6]
        if pref not in seen_prefix:
            seen_prefix.add(pref)
            chosen.append(r)
            chosen_ids.add(uid)
            if len(chosen) == count:
                return chosen
    for r in cand:
        if r["id"] not in chosen_ids:
            chosen.append(r)
            chosen_ids.add(r["id"])
            if len(chosen) == count:
                break
    return chosen


def cmd_make_overfit_subset(args) -> int:
    rows = _read_jsonl(args.train)
    if getattr(args, "speakers", None):
        target_speakers = [VOICE_ALIASES.get(s.strip().upper(), s.strip().upper()) for s in args.speakers.split(",") if s.strip()]
    else:
        found_speakers = sorted(set(VOICE_ALIASES.get(r.get("speaker", "F1").strip().upper(), r.get("speaker", "F1").strip().upper()) for r in rows))
        target_speakers = found_speakers if found_speakers else ["F1", "M1"]
    per_spk = args.count // len(target_speakers)
    picked = []
    for spk in target_speakers:
        cand = [r for r in rows if VOICE_ALIASES.get(r.get("speaker", "F1").strip().upper(), r.get("speaker", "F1").strip().upper()) == spk]
        if len(cand) < per_spk:
            raise ValueError(f"Not enough {spk} rows ({len(cand)} < {per_spk}) in {args.train}")
        picked.extend(_pick_diverse_rows(cand, per_spk))
    _write_jsonl(args.output, picked)
    src_meta = args.train.parent / "annotations.json"
    if src_meta.exists():
        (args.output.parent / "annotations.json").write_text(src_meta.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Wrote {len(picked)} balanced overfit utterances -> {args.output}")
    return 0


@torch.inference_mode()
def _synthesize_mode(model: TinyVocaZh, item: dict, mode: str) -> np.ndarray:
    c = model.config
    tokens = item["tokens"][None]
    stress = item["stress"][None]
    token_lengths = torch.tensor([len(item["tokens"])], dtype=torch.long)
    speakers = torch.tensor([item["speaker"]], dtype=torch.long)
    gt_durations = item["durations"][None]
    gt_prosody = item["prosody"][None]

    if mode == "C":
        wave, lengths, _ = model.synthesize(tokens, stress, token_lengths, speakers, seed=0)
        return limit_peak(wave[0, : int(lengths[0])]).cpu().numpy().astype(np.float32)

    hidden, token_mask = model.encode(tokens, stress, token_lengths, speakers)
    frames, frame_mask, frame_lengths = model.expand(hidden, gt_durations, token_mask, speakers)
    prosody_hidden, prediction = model.predict_prosody(frames, frame_mask)

    if mode == "A":
        condition = gt_prosody
        pitch_log = gt_prosody[..., 0]
    elif mode == "B":
        condition = model.hard_prosody(prediction)
        pitch_log = condition[..., 0]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    acoustic = model.decode(prosody_hidden, condition.to(prosody_hidden.dtype), frame_mask)
    phone = model.phone_tokens[tokens].gather(
        1,
        torch.searchsorted(gt_durations.cumsum(1), torch.arange(frames.shape[1])[None], right=True).clamp(
            max=tokens.shape[1] - 1
        ),
    ) & frame_mask
    gate = model.pause_gate(phone, hidden.dtype)
    noise = torch.randn(1, int(frame_lengths[0]) * c.hop, generator=torch.Generator().manual_seed(0))
    wave = model.vocoder(acoustic, model.frequency(pitch_log), frame_lengths, noise=noise * gate, voiced=condition[..., 1]) * gate
    return limit_peak(wave[0, : int(frame_lengths[0]) * c.hop]).cpu().numpy().astype(np.float32)


def cmd_overfit_report(args) -> int:
    cfg = Config()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = TinyVocaZh(Config.from_dict(ckpt["config"]))
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    rows = _read_jsonl(args.manifest)
    manifest_map = {r["id"]: r for r in _read_jsonl(args.raw_manifest)} if args.raw_manifest else {}
    dataset = AnnotatedDataset(args.manifest, model.config, acoustic_root=args.features, cache=True)
    asr = load_asr(backend=args.asr_backend, device="cpu")

    teacher_cer = args.teacher_cer
    if teacher_cer is None and args.asr_floor is not None and args.asr_floor.exists():
        floor_data = json.loads(args.asr_floor.read_text(encoding="utf-8"))
        means = [v["mean"] for v in floor_data.get("teacher_cer_by_speaker", {}).values() if v.get("mean") is not None]
        teacher_cer = max(means) if means else 0.05
    if teacher_cer is None:
        teacher_cer = 0.05

    cers = {"A": [], "B": [], "C": []}
    cers_by_spk = {"A": {}, "B": {}, "C": {}}
    eval_dur_errs = []
    with torch.inference_mode():
        for idx, rec in enumerate(rows):
            text = _resolve_text(rec, manifest_map)
            item = dataset[idx]
            spk_idx = int(item["speaker"])
            spk_name = model.config.speakers[spk_idx] if spk_idx < len(model.config.speakers) else f"SPK_{spk_idx}"
            h, tm = model.encode(
                item["tokens"][None],
                item["stress"][None],
                torch.tensor([len(item["tokens"])], dtype=torch.long),
                torch.tensor([item["speaker"]], dtype=torch.long),
            )
            pred_dur = model.predict_durations(h, tm, item["tokens"][None])[0]
            gt_total = max(1, int(item["durations"].sum()))
            eval_dur_errs.append(abs(int(pred_dur.sum()) - gt_total) / gt_total)
            for mode in ("A", "B", "C"):
                audio = _synthesize_mode(model, item, mode)
                hyp = transcribe_asr(asr, audio, sample_rate=cfg.sample_rate).text
                err = compute_cer(text, hyp)
                cers[mode].append(err)
                cers_by_spk[mode].setdefault(spk_name, []).append(err)
    mean_a = float(np.mean(cers["A"]))
    mean_b = float(np.mean(cers["B"]))
    mean_c = float(np.mean(cers["C"]))
    mean_eval_dur_err = float(np.mean(eval_dur_errs)) if eval_dur_errs else None

    train_logs = _read_jsonl(args.train_log) if args.train_log and args.train_log.exists() else []
    mel_first = train_logs[0].get("mel") if train_logs else None
    mel_last = train_logs[-1].get("mel") if train_logs else None
    dur_err_last = train_logs[-1].get("duration_length_error") if train_logs else None

    checks = {
        "mode_A_le_teacher_plus_0.10": mean_a <= teacher_cer + 0.10,
        "mode_B_minus_A_le_0.05": (mean_b - mean_a) <= 0.05,
        "mode_C_minus_B_le_0.05": (mean_c - mean_b) <= 0.05,
        "eval_dur_err_le_0.05": mean_eval_dur_err is not None and mean_eval_dur_err <= 0.05,
        "train_mel_dropped_40pct": (mel_first is not None and mel_last is not None and mel_last <= 0.60 * mel_first),
    }

    diagnosis = []
    if not checks["mode_A_le_teacher_plus_0.10"]:
        diagnosis.append("Mode A failed -> inspect SourceFilter vocoder, mel/energy scale, hop, or expand()")
    elif not checks["mode_B_minus_A_le_0.05"]:
        diagnosis.append("Mode A ok but B failed -> inspect prosody_stack/head, hard_prosody clamps, or voicing")
    elif not checks["mode_C_minus_B_le_0.05"]:
        diagnosis.append("Mode B ok but C failed -> inspect predict_durations, pause_gate, or synthesize() constraints")

    report = {
        "gate": "G2_overfit",
        "asr_backend": asr.model_name,
        "utterances": len(rows),
        "teacher_cer_baseline": round(teacher_cer, 4),
        "cer_modes": {
            "A_gt_all": _summarize(cers["A"]),
            "B_gt_durations": _summarize(cers["B"]),
            "C_free_running": _summarize(cers["C"]),
        },
        "cer_modes_by_speaker": {
            mode: {spk: _summarize(vals) for spk, vals in sorted(spk_dict.items())}
            for mode, spk_dict in cers_by_spk.items()
        },
        "train_metrics": {
            "mel_first": mel_first,
            "mel_last": mel_last,
            "duration_length_error_last": dur_err_last,
            "eval_duration_length_error": round(mean_eval_dur_err, 4) if mean_eval_dur_err is not None else None,
        },
        "checks": checks,
        "diagnosis": diagnosis,
        "passed": all(checks.values()),
    }
    _write_report(args.output, report)
    return 0 if report["passed"] else 1


def cmd_make_ablation_splits(args) -> int:
    clean_train = {r["id"]: r for r in _read_jsonl(args.clean_annotations / "train.jsonl")}
    dirty_train = {r["id"]: r for r in _read_jsonl(args.dirty_annotations / "train.jsonl")}
    shared_ids = sorted(set(clean_train.keys()) & set(dirty_train.keys()))

    if getattr(args, "speakers", None):
        target_speakers = [VOICE_ALIASES.get(s.strip().upper(), s.strip().upper()) for s in args.speakers.split(",") if s.strip()]
    else:
        found_speakers = sorted(set(VOICE_ALIASES.get(clean_train[uid].get("speaker", "F1").strip().upper(), clean_train[uid].get("speaker", "F1").strip().upper()) for uid in shared_ids))
        target_speakers = found_speakers if found_speakers else ["F1", "M1"]

    ids_by_spk = {spk: [uid for uid in shared_ids if VOICE_ALIASES.get(clean_train[uid].get("speaker", "F1").strip().upper(), clean_train[uid].get("speaker", "F1").strip().upper()) == spk] for spk in target_speakers}
    valid_spks = [spk for spk, ids in ids_by_spk.items() if len(ids) > 0]
    if not valid_spks:
        raise ValueError(f"Insufficient shared clean/dirty utterances for speakers: {target_speakers}")

    per_spk = min([len(ids_by_spk[spk]) for spk in valid_spks] + [args.count // len(valid_spks)])
    if per_spk == 0:
        counts_repr = ", ".join(f"{spk}={len(ids_by_spk[spk])}" for spk in target_speakers)
        raise ValueError(f"Insufficient shared clean/dirty utterances ({counts_repr})")

    picked = []
    for spk in valid_spks:
        picked.extend(ids_by_spk[spk][:per_spk])

    clean_val = {r["id"]: r for r in _read_jsonl(args.clean_annotations / "validation.jsonl")}
    dirty_val = {r["id"]: r for r in _read_jsonl(args.dirty_annotations / "validation.jsonl")}
    shared_val_ids = sorted(set(clean_val.keys()) & set(dirty_val.keys()))
    if not shared_val_ids:
        raise ValueError("No shared validation utterances between clean and dirty annotations")

    args.output.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.output / "clean" / "train.jsonl", [clean_train[i] for i in picked])
    _write_jsonl(args.output / "dirty" / "train.jsonl", [dirty_train[i] for i in picked])
    _write_jsonl(args.output / "clean" / "validation.jsonl", [clean_val[i] for i in shared_val_ids])
    _write_jsonl(args.output / "dirty" / "validation.jsonl", [dirty_val[i] for i in shared_val_ids])
    for name, src_dir in (("clean", args.clean_annotations), ("dirty", args.dirty_annotations)):
        src_meta = src_dir / "annotations.json"
        if src_meta.exists():
            (args.output / name / "annotations.json").write_text(src_meta.read_text(encoding="utf-8"), encoding="utf-8")
    counts_desc = " + ".join(f"{per_spk} {spk}" for spk in valid_spks)
    print(
        f"Prepared G3 ablation splits: {len(picked)} train ({counts_desc}), "
        f"{len(shared_val_ids)} shared validation -> {args.output}"
    )
    return 0


@torch.no_grad()
def _eval_ckpt_by_speaker(ckpt_path: Path, val_manifest: Path, features_dir: Path) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = Config.from_dict(ckpt["config"])
    sys_m = TrainingSystem(cfg)
    sys_m.model.load_state_dict(ckpt["model"], strict=True)
    sys_m.eval()
    ds = AnnotatedDataset(val_manifest, cfg, acoustic_root=features_dir, cache=False)
    by_spk: dict[str, list[dict]] = {}
    for i in range(len(ds)):
        row = ds.rows[i]
        by_spk.setdefault(row.get("speaker", "F1"), []).append(ds[i])

    out = {"all": {}, "by_speaker": {}}
    all_items = [ds[i] for i in range(len(ds))]
    for label, items in [("all", all_items), *sorted(by_spk.items())]:
        batch = collate(items, device="cpu")
        _, terms, _ = sys_m.objective(batch, teacher_probability=0.0)
        metrics = {
            "mel": round(float(terms["mel"].item()), 4),
            "duration_length_error": round(float(terms["duration_length_error"].item()), 4),
            "pitch_error_semitones": round(float(terms["pitch_error_semitones"].item()), 4),
            "voicing_accuracy": round(float(terms["voicing_accuracy"].item()), 4),
        }
        if label == "all":
            out["all"] = metrics
        else:
            out["by_speaker"][label] = metrics
    return out


def cmd_ablation_report(args) -> int:
    steps = [int(s) for s in args.steps.split(",")]
    clean_eval = {}
    dirty_eval = {}
    seed2_eval = {}
    for st in steps:
        c_ckpt = args.clean_dir / f"checkpoint_{st:06d}.pt"
        d_ckpt = args.dirty_dir / f"checkpoint_{st:06d}.pt"
        clean_eval[st] = _eval_ckpt_by_speaker(c_ckpt, args.clean_val, args.clean_features)
        dirty_eval[st] = _eval_ckpt_by_speaker(d_ckpt, args.dirty_val, args.dirty_features)
        if args.seed2_dir is not None:
            s2_ckpt = args.seed2_dir / f"checkpoint_{st:06d}.pt"
            if s2_ckpt.exists():
                seed2_eval[st] = _eval_ckpt_by_speaker(s2_ckpt, args.clean_val, args.clean_features)

    # Check step 2000 & 3000 improvements (or last two requested steps)
    eval_steps = steps[-2:] if len(steps) >= 2 else steps
    s_first, s_last = steps[0], steps[-1]
    clean_beats_dirty = all(
        clean_eval[st]["all"]["duration_length_error"] < dirty_eval[st]["all"]["duration_length_error"]
        and clean_eval[st]["all"]["mel"] < dirty_eval[st]["all"]["mel"]
        for st in eval_steps
    )
    non_rebound = (
        clean_eval[s_last]["all"]["mel"] <= clean_eval[s_first]["all"]["mel"] * 1.02
        and clean_eval[s_last]["all"]["duration_length_error"] <= clean_eval[s_first]["all"]["duration_length_error"] * 1.02
    )
    per_speaker_ok = all(
        clean_eval[s_last]["by_speaker"][spk]["duration_length_error"]
        < dirty_eval[s_last]["by_speaker"][spk]["duration_length_error"]
        and clean_eval[s_last]["by_speaker"][spk]["mel"] < dirty_eval[s_last]["by_speaker"][spk]["mel"]
        for spk in clean_eval[s_last]["by_speaker"]
        if spk in dirty_eval[s_last]["by_speaker"]
    )
    seed_margin_ok = True
    if seed2_eval and s_last in seed2_eval:
        mel_margin = dirty_eval[s_last]["all"]["mel"] - clean_eval[s_last]["all"]["mel"]
        dur_margin = dirty_eval[s_last]["all"]["duration_length_error"] - clean_eval[s_last]["all"]["duration_length_error"]
        mel_var = abs(clean_eval[s_last]["all"]["mel"] - seed2_eval[s_last]["all"]["mel"])
        dur_var = abs(clean_eval[s_last]["all"]["duration_length_error"] - seed2_eval[s_last]["all"]["duration_length_error"])
        seed_margin_ok = (mel_margin > mel_var) and (dur_margin > dur_var)

    # Optional Mode B & C CER at final step for logging only
    cer_ref = {}
    if args.record_cer:
        asr = load_asr(backend=args.asr_backend, device="cpu")
        ckpt = torch.load(args.clean_dir / f"checkpoint_{s_last:06d}.pt", map_location="cpu", weights_only=True)
        model = TinyVocaZh(Config.from_dict(ckpt["config"]))
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        ds = AnnotatedDataset(args.clean_val, model.config, acoustic_root=args.clean_features, cache=False)
        for mode in ("B", "C"):
            vals = []
            for idx, rec in enumerate(ds.rows[: min(len(ds.rows), 30)]):
                audio = _synthesize_mode(model, ds[idx], mode)
                hyp = transcribe_asr(asr, audio, sample_rate=model.config.sample_rate).text
                vals.append(compute_cer(rec["text"], hyp))
            cer_ref[f"mode_{mode}"] = _summarize(vals)

    checks = {
        "clean_beats_dirty_at_eval_steps": clean_beats_dirty,
        "clean_non_rebound": non_rebound,
        "per_speaker_improved": per_speaker_ok,
        "beats_seed_variance": seed_margin_ok,
    }
    report = {
        "gate": "G3_ablation",
        "steps": steps,
        "clean": clean_eval,
        "dirty": dirty_eval,
        "seed2": seed2_eval or None,
        "cer_reference_only": cer_ref or None,
        "checks": checks,
        "passed": all(checks.values()),
    }
    _write_report(args.output, report)
    return 0 if report["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="tiny-voca-zh training verification gates")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_res = sub.add_parser("rescreen")
    p_res.add_argument("--manifest", type=Path, required=True)
    p_res.add_argument("--output", type=Path, required=True)
    p_res.add_argument("--audio-root", type=Path, default=None)
    p_res.add_argument("--threshold", type=float, default=None)
    p_res.add_argument("--asr-backend", type=str, default="auto")
    p_res.add_argument("--limit", type=int, default=None)

    p_prov = sub.add_parser("provenance")
    p_prov.add_argument("--manifest", type=Path, required=True)
    p_prov.add_argument("--features", type=Path, required=True)
    p_prov.add_argument("--annotations", type=Path, required=True)
    p_prov.add_argument("--min-val", type=int, default=60)
    p_prov.add_argument("--output", type=Path, default=None)

    p_fl = sub.add_parser("asr-floor")
    p_fl.add_argument("--annotations", type=Path, required=True)
    p_fl.add_argument("--features", type=Path, required=True)
    p_fl.add_argument("--manifest", type=Path, default=None)
    p_fl.add_argument("--asr-backend", type=str, default="auto")
    p_fl.add_argument("--max-floor", type=float, default=0.15)
    p_fl.add_argument("--min-random-cer", type=float, default=0.90)
    p_fl.add_argument("--random-count", type=int, default=20)
    p_fl.add_argument("--limit", type=int, default=None)
    p_fl.add_argument("--seed", type=int, default=20261116)
    p_fl.add_argument("--output", type=Path, default=None)

    p_al = sub.add_parser("alignment")
    p_al.add_argument("--annotations", type=Path, required=True)
    p_al.add_argument("--features", type=Path, required=True)
    p_al.add_argument("--manifest", type=Path, default=None)
    p_al.add_argument("--asr-backend", type=str, default="auto")
    p_al.add_argument("--clause-limit", type=int, default=60)
    p_al.add_argument("--sample-count", type=int, default=5)
    p_al.add_argument("--listen-dir", type=Path, default=None)
    p_al.add_argument("--output", type=Path, default=None)
    p_al.add_argument("--f0-limit", type=int, default=60)
    p_al.add_argument("--max-f0-error", type=float, default=0.10)

    p_mo = sub.add_parser("make-overfit-subset")
    p_mo.add_argument("--train", type=Path, required=True)
    p_mo.add_argument("--output", type=Path, required=True)
    p_mo.add_argument("--count", type=int, default=32)
    p_mo.add_argument("--speakers", type=str, default=None, help="Comma-separated speakers to balance (default: auto-detect from train.jsonl, e.g. F1,M1,F2,F3)")

    p_ov = sub.add_parser("overfit-report")
    p_ov.add_argument("--checkpoint", type=Path, required=True)
    p_ov.add_argument("--manifest", type=Path, required=True)
    p_ov.add_argument("--features", type=Path, required=True)
    p_ov.add_argument("--raw-manifest", type=Path, default=None)
    p_ov.add_argument("--train-log", type=Path, default=None)
    p_ov.add_argument("--asr-floor", type=Path, default=None)
    p_ov.add_argument("--teacher-cer", type=float, default=None)
    p_ov.add_argument("--asr-backend", type=str, default="auto")
    p_ov.add_argument("--output", type=Path, default=None)

    p_ma = sub.add_parser("make-ablation-splits")
    p_ma.add_argument("--clean-annotations", type=Path, required=True)
    p_ma.add_argument("--dirty-annotations", type=Path, required=True)
    p_ma.add_argument("--output", type=Path, required=True)
    p_ma.add_argument("--count", type=int, default=1000)
    p_ma.add_argument("--speakers", type=str, default=None, help="Comma-separated speakers to balance (default: auto-detect from shared utterances, e.g. F1,M1,F2,F3)")

    p_ab = sub.add_parser("ablation-report")
    p_ab.add_argument("--clean-dir", type=Path, required=True)
    p_ab.add_argument("--dirty-dir", type=Path, required=True)
    p_ab.add_argument("--clean-val", type=Path, required=True)
    p_ab.add_argument("--dirty-val", type=Path, required=True)
    p_ab.add_argument("--clean-features", type=Path, required=True)
    p_ab.add_argument("--dirty-features", type=Path, required=True)
    p_ab.add_argument("--seed2-dir", type=Path, default=None)
    p_ab.add_argument("--steps", type=str, default="1500,2000,3000")
    p_ab.add_argument("--asr-backend", type=str, default="auto")
    p_ab.add_argument("--record-cer", action="store_true")
    p_ab.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()
    dispatch = {
        "rescreen": cmd_rescreen,
        "provenance": cmd_provenance,
        "asr-floor": cmd_asr_floor,
        "alignment": cmd_alignment,
        "make-overfit-subset": cmd_make_overfit_subset,
        "overfit-report": cmd_overfit_report,
        "make-ablation-splits": cmd_make_ablation_splits,
        "ablation-report": cmd_ablation_report,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
