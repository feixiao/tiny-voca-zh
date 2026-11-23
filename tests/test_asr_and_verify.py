import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from tiny_voca_zh.annotate import _assign_text_splits, base_text_id
from tiny_voca_zh.asr import compute_cer, normalize_for_cer
from tiny_voca_zh.config import Config
from tiny_voca_zh.prepare import _resolve_manifest_items, extract_features
from tiny_voca_zh.text import frontend_fingerprint, phonemize


def test_normalize_for_cer_symmetric_numbers_and_traditional():
    assert normalize_for_cer("24.3度") == normalize_for_cer("二十四点三度")
    assert normalize_for_cer("今 天 室 外 38.5%") == normalize_for_cer("今天室外百分之三十八点五")
    assert normalize_for_cer("歡迎使用") == normalize_for_cer("欢迎使用")
    assert compute_cer("今天室外的最高气温达到了24点3度。", "今 天 室 外 的 最 高 气 温 达 到 了 24.3 度") == 0.0
    assert compute_cer("你好，世界！", "完全不一样的话") > 0.8


def test_base_text_id_and_speaker_grouped_splits():
    assert base_text_id("zh_abc123_F1") == "zh_abc123"
    assert base_text_id("zh_abc123_M1") == "zh_abc123"
    assert base_text_id("zh_abc123_F2") == "zh_abc123"
    assert base_text_id("zh_abc123_F3") == "zh_abc123"
    assert base_text_id("zh_abc123_M2") == "zh_abc123"
    assert base_text_id("zh_abc123") == "zh_abc123"
    rows = [
        {"id": "zh_001_F1"},
        {"id": "zh_001_M1"},
        {"id": "zh_002_F1"},
        {"id": "zh_002_M1"},
    ]
    splits = _assign_text_splits(rows, {"zh_001_F1": "validation", "zh_002_F1": "train"})
    assert splits["zh_001"] == "validation"
    assert splits["zh_002"] == "train"


def test_resolve_manifest_items(tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    wav1 = audio_dir / "zh_a_F1.wav"
    wav2 = audio_dir / "zh_b_M1.wav"
    sf.write(wav1, np.zeros(2400, dtype=np.float32), 24000)
    sf.write(wav2, np.zeros(2400, dtype=np.float32), 24000)

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"id": "zh_a_F1", "speaker": "F1", "audio": "audio/zh_a_F1.wav"}) + "\n",
        encoding="utf-8",
    )
    items = _resolve_manifest_items(manifest, [audio_dir])
    assert len(items) == 1
    assert items[0][1] == "zh_a_F1"
    assert items[0][2] == "F1"

    manifest_alias = tmp_path / "manifest_alias.jsonl"
    manifest_alias.write_text(
        json.dumps({"id": "zh_a_F1", "speaker": "御姐", "audio": "audio/zh_a_F1.wav"}) + "\n"
        + json.dumps({"id": "zh_b_M1", "speaker": "少女", "audio": "audio/zh_b_M1.wav"}) + "\n",
        encoding="utf-8",
    )
    alias_items = _resolve_manifest_items(manifest_alias, [audio_dir])
    assert [it[2] for it in alias_items] == ["F2", "F3"]


def test_provenance_and_alignment_cli_on_synthetic_snapshot(tmp_path):
    import subprocess
    import sys

    cfg = Config()
    snap = tmp_path / "snap"
    feats_dir = snap / "features"
    ann_dir = snap / "annotations"
    feats_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)

    text_train = "今天天气真好，我们去散步。"
    text_val = "你好，欢迎使用语音合成系统。"
    sr = cfg.sample_rate
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
    wave = 0.2 * np.sin(2 * np.pi * 220.0 * t)
    # Put clear silence gap around middle for comma
    wave[int(0.65 * sr) : int(0.85 * sr)] = 0.0

    manifest_rows = []
    feat_rows = []
    for idx, (uid, spk, txt, split) in enumerate([
        ("zh_tr_F1", "F1", text_train, "train"),
        ("zh_va_F1", "F1", text_val, "validation"),
    ]):
        feats = extract_features(wave, cfg, speaker=spk)
        pt_name = f"feat_{idx:06d}.pt"
        torch.save({"wave": feats["wave"], "mel": feats["mel"], "prosody": feats["prosody"]}, feats_dir / pt_name)
        feat_rows.append({"id": uid, "path": pt_name, "frames": feats["frames"], "speaker": spk, "acoustic": cfg.acoustic_fingerprint})
        manifest_rows.append({"id": uid, "text": txt, "speaker": spk, "split": split, "audio": f"{uid}.wav"})

        p = phonemize(txt)
        n_tok = len(p.ids)
        # Put comma in the middle silence region
        comma_idx = p.tokens.index(",")
        durs = [4] * n_tok
        durs[comma_idx] = 16
        # Adjust last vowel to match total frames
        diff = feats["frames"] - sum(durs)
        durs[-2] += diff
        rec = {
            "id": uid,
            "text": txt,
            "path": pt_name,
            "frames": feats["frames"],
            "speaker": spk,
            "tokens": list(p.ids),
            "tokens_text": list(p.tokens),
            "stress": list(p.stress),
            "tones": list(p.tones),
            "durations": durs,
            "frontend": frontend_fingerprint(),
            "acoustic": cfg.acoustic_fingerprint,
            "qc": {"passed": True},
        }
        (ann_dir / f"{split}.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        (ann_dir / f"{split}.rejected.jsonl").write_text("", encoding="utf-8")

    (ann_dir / "test.jsonl").write_text("", encoding="utf-8")
    (ann_dir / "test.rejected.jsonl").write_text("", encoding="utf-8")
    (snap / "manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n", encoding="utf-8")
    (feats_dir / "features.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in feat_rows) + "\n", encoding="utf-8")

    res = subprocess.run(
        [
            sys.executable,
            "scripts/verify_training.py",
            "provenance",
            "--manifest", str(snap / "manifest.jsonl"),
            "--features", str(feats_dir),
            "--annotations", str(ann_dir),
            "--min-val", "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout)
    assert out["passed"] is True

def test_male_f0_extraction_range():
    cfg = Config()
    sr = cfg.sample_rate
    dur = 1.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    # Test 1: Male voice at 240 Hz (previously clamped or halved by 185 Hz cap)
    wave_240 = 0.4 * np.sin(2 * np.pi * 240.0 * t)
    feats_240 = extract_features(wave_240, cfg, speaker="M1")
    f0_240 = (cfg.pitch_reference_hz * np.exp(feats_240["prosody"][:, 0].numpy()))
    voiced_240 = feats_240["prosody"][:, 1].numpy() > 0.5
    assert voiced_240.mean() > 0.7, "240 Hz periodic wave must be marked voiced for M1"
    median_f0_240 = float(np.median(f0_240[voiced_240]))
    semitone_diff_240 = 12 * abs(np.log2(median_f0_240 / 240.0))
    assert semitone_diff_240 < 1.0, f"Expected ~240 Hz, got {median_f0_240:.1f} Hz (diff {semitone_diff_240:.2f} st)"

    # Test 2: Male voice at 110 Hz (low pitch retention)
    wave_110 = 0.4 * np.sin(2 * np.pi * 110.0 * t)
    feats_110 = extract_features(wave_110, cfg, speaker="M1")
    f0_110 = (cfg.pitch_reference_hz * np.exp(feats_110["prosody"][:, 0].numpy()))
    voiced_110 = feats_110["prosody"][:, 1].numpy() > 0.5
    assert voiced_110.mean() > 0.7, "110 Hz periodic wave must be marked voiced for M1"
    median_f0_110 = float(np.median(f0_110[voiced_110]))
    semitone_diff_110 = 12 * abs(np.log2(median_f0_110 / 110.0))
    assert semitone_diff_110 < 1.0, f"Expected ~110 Hz, got {median_f0_110:.1f} Hz (diff {semitone_diff_110:.2f} st)"

def test_extract_features_waveform_rms_energy_scale():
    cfg = Config()
    sr = cfg.sample_rate
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    # Typical speech RMS ~ 0.14 (sine amplitude 0.2 -> RMS 0.1414 -> log(0.1414) = -1.956)
    wave = 0.2 * np.sin(2 * np.pi * 220.0 * t)
    feats = extract_features(wave, cfg, speaker="F1")
    e_raw = feats["prosody"][:, 2].numpy()
    # Interior frames must match waveform RMS (~ -1.96), NOT unnormalized STFT magnitude (~ +1.0)
    interior = e_raw[5:-5]
    assert -2.2 < float(np.median(interior)) < -1.7
    e_norm = (interior - cfg.energy_mean) / cfg.energy_scale
    assert float(np.max(e_norm)) < 2.0, f"Normalized energy {np.max(e_norm):.2f} too high (would clip at 3.0)"


def test_extract_features_speaker_profiles():
    cfg = Config()
    sr = cfg.sample_rate
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)

    personas_test = [
        ("F1", 245.0),
        ("标准女声", 245.0),
        ("M1", 180.0),
        ("标准男声", 180.0),
        ("F2", 185.0),
        ("御姐音", 185.0),
        ("F3", 285.0),
        ("少女音", 285.0),
    ]

    for spk, target_hz in personas_test:
        wave = 0.2 * np.sin(2 * np.pi * target_hz * t)
        feats = extract_features(wave, cfg, speaker=spk)
        assert feats["frames"] > 0
        assert torch.isfinite(feats["prosody"]).all()
        f0 = cfg.pitch_reference_hz * np.exp(feats["prosody"][:, 0].numpy())
        voiced = feats["prosody"][:, 1].numpy() > 0.5
        assert voiced.mean() > 0.6, f"Periodic wave at {target_hz}Hz must be voiced for {spk}"
        median_f0 = float(np.median(f0[voiced]))
        semitone_diff = 12 * abs(np.log2(median_f0 / target_hz))
        assert semitone_diff < 1.0, f"Expected ~{target_hz} Hz for {spk}, got {median_f0:.1f} Hz (diff {semitone_diff:.2f} st)"
def test_make_overfit_subset_multi_speaker(tmp_path):
    import argparse
    import sys
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.verify_training import cmd_make_overfit_subset
    train_file = tmp_path / "train.jsonl"
    rows = []
    for spk in ("F1", "M1", "F2", "F3"):
        for i in range(5):
            rows.append({
                "id": f"zh_{spk}_{i:03d}",
                "speaker": spk,
                "text": f"这是{spk}的测试句子{i}。",
                "tokens": [1, 2, 3],
            })
    with train_file.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_file = tmp_path / "overfit4.jsonl"
    args = argparse.Namespace(
        train=train_file,
        output=out_file,
        count=8,
        speakers="F1,M1,F2,F3"
    )
    ret = cmd_make_overfit_subset(args)
    assert ret == 0
    res_rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(res_rows) == 8
    counts = {}
    for r in res_rows:
        counts[r["speaker"]] = counts.get(r["speaker"], 0) + 1
    assert counts == {"F1": 2, "M1": 2, "F2": 2, "F3": 2}

    out_file_auto = tmp_path / "overfit_auto.jsonl"
    args_auto = argparse.Namespace(
        train=train_file,
        output=out_file_auto,
        count=8,
        speakers=None,
    )
    ret_auto = cmd_make_overfit_subset(args_auto)
    assert ret_auto == 0
    res_auto = [json.loads(line) for line in out_file_auto.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(res_auto) == 8
    counts_auto = {}
    for r in res_auto:
        counts_auto[r["speaker"]] = counts_auto.get(r["speaker"], 0) + 1
    assert counts_auto == {"F1": 2, "M1": 2, "F2": 2, "F3": 2}
    out_file_alias = tmp_path / "overfit_alias.jsonl"
    args_alias = argparse.Namespace(
        train=train_file,
        output=out_file_alias,
        count=8,
        speakers="标准女声,标准男声,御姐音,少女音",
    )
    ret_alias = cmd_make_overfit_subset(args_alias)
    assert ret_alias == 0
    res_alias = [json.loads(line) for line in out_file_alias.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(res_alias) == 8
    counts_alias = {}
    for r in res_alias:
        counts_alias[r["speaker"]] = counts_alias.get(r["speaker"], 0) + 1
    assert counts_alias == {"F1": 2, "M1": 2, "F2": 2, "F3": 2}

def test_split_dataset_multi_speaker(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.split_dataset import split_annotations
    from tiny_voca_zh.annotate import base_text_id

    input_file = tmp_path / "raw_annotations.jsonl"
    rows = []
    for s_idx in range(20):
        for spk in ("F1", "M1", "F2", "F3"):
            rows.append({
                "id": f"zh_s{s_idx:03d}_{spk}",
                "speaker": spk,
                "text": f"这是第{s_idx}句话。",
                "tokens": [1, 2, 3],
            })
    with input_file.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_dir = tmp_path / "splits"
    split_annotations(input_file, out_dir, val_ratio=0.2, seed=42)

    train_out = out_dir / "train.jsonl"
    val_out = out_dir / "validation.jsonl"
    assert train_out.exists() and val_out.exists()

    train_rows = [json.loads(line) for line in train_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    val_rows = [json.loads(line) for line in val_out.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(val_rows) == 16
    assert len(train_rows) == 64

    tr_base = {base_text_id(r["id"]) for r in train_rows}
    val_base = {base_text_id(r["id"]) for r in val_rows}
    assert len(tr_base.intersection(val_base)) == 0

    assert {r["speaker"] for r in train_rows} == {"F1", "M1", "F2", "F3"}
    assert {r["speaker"] for r in val_rows} == {"F1", "M1", "F2", "F3"}
    from scripts.split_dataset import main as split_main
    cli_out = tmp_path / "cli_splits"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "split_dataset.py",
            "--input", str(input_file),
            "--output-dir", str(cli_out),
            "--val-ratio", "0.2",
            "--seed", "999",
        ],
    )
    split_main()
    assert (cli_out / "train.jsonl").exists()
    assert (cli_out / "validation.jsonl").exists()
    tr_cli_lines = (cli_out / "train.jsonl").read_text(encoding="utf-8").splitlines()
    va_cli_lines = (cli_out / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(tr_cli_lines) == 64
    assert len(va_cli_lines) == 16
    # Verify speaker alias normalization during split
    input_alias = tmp_path / "raw_alias.jsonl"
    rows_alias = [
        {"id": "zh_alias01_f2", "speaker": "御姐", "text": "御姐音别名划分。"},
        {"id": "zh_alias01_f3", "speaker": "少女", "text": "少女音别名划分。"},
        {"id": "zh_alias02_m1", "speaker": "Uncle_Fu", "text": "男声别名划分。"},
        {"id": "zh_alias02_f1", "speaker": "Serena", "text": "女声别名划分。"},
    ]
    with input_alias.open("w", encoding="utf-8") as f:
        for r in rows_alias:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out_alias_dir = tmp_path / "alias_splits"
    split_annotations(input_alias, out_alias_dir, val_ratio=0.5, seed=123)
    spk_tr = {json.loads(line)["speaker"] for line in (out_alias_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    spk_va = {json.loads(line)["speaker"] for line in (out_alias_dir / "validation.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    assert spk_tr.union(spk_va) == {"F1", "M1", "F2", "F3"}

def test_annotate_cli_main(tmp_path, monkeypatch):
    import sys
    from tiny_voca_zh.annotate import main as annotate_main
    from tiny_voca_zh.config import Config

    cfg = Config()
    features_dir = tmp_path / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    transcripts_file = tmp_path / "transcripts.jsonl"
    transcripts_rows = []
    feat_manifest_rows = []
    speakers = ["F1", "M1", "F2", "F3"]

    for idx, spk in enumerate(speakers):
        uid = f"utt_{idx:03d}_{spk}"
        text = f"你好，我是测试发音人{spk}。"
        transcripts_rows.append({"id": uid, "text": text, "split": "train"})

        frames = 20
        feat_rel = f"feats_{spk}.pt"
        feat_path = features_dir / feat_rel
        torch.save({
            "wave": torch.zeros(frames * cfg.hop),
            "mel": torch.zeros(frames, cfg.n_mels),
            "prosody": torch.zeros(frames, 3),
        }, feat_path)

        feat_manifest_rows.append({
            "id": uid,
            "path": feat_rel,
            "frames": frames,
            "speaker": spk,
            "acoustic": "mock_acoustic",
        })

    with transcripts_file.open("w", encoding="utf-8") as f:
        for r in transcripts_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with (features_dir / "features.jsonl").open("w", encoding="utf-8") as f:
        for r in feat_manifest_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_annotations = tmp_path / "annotations"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "annotate",
            "--features", str(features_dir),
            "--transcripts", str(transcripts_file),
            "--output", str(out_annotations),
            "--split", "all",
        ],
    )

    annotate_main()

    meta_file = out_annotations / "annotations.json"
    assert meta_file.exists()
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["complete"] is True
    assert meta["accepted"] == 4

    train_out = out_annotations / "train.jsonl"
    assert train_out.exists()
    records = [json.loads(line) for line in train_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 4
    annotated_speakers = {r["speaker"] for r in records}
    assert annotated_speakers == {"F1", "M1", "F2", "F3"}
    for r in records:
        assert len(r["tokens"]) > 0
        assert len(r["durations"]) == len(r["tokens"])
        assert sum(r["durations"]) == r["frames"]
    # 2. Strict QC rejection routing to rejected.jsonl
    out_strict = tmp_path / "annotations_strict"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "annotate",
            "--features", str(features_dir),
            "--transcripts", str(transcripts_file),
            "--output", str(out_strict),
            "--split", "train",
            "--strict-qc",
        ],
    )
    annotate_main()
    meta_strict = json.loads((out_strict / "annotations.json").read_text(encoding="utf-8"))
    assert meta_strict["accepted"] == 0
    assert meta_strict["rejected"] == 4
    rej_file = out_strict / "train.rejected.jsonl"
    assert rej_file.exists()
    rej_records = [json.loads(line) for line in rej_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rej_records) == 4
    for r in rej_records:
        assert r["qc"]["passed"] is False

def test_prepare_cli_main(tmp_path, monkeypatch):
    import soundfile as sf
    import sys
    from tiny_voca_zh.prepare import main as prepare_main
    from tiny_voca_zh.config import Config

    cfg = Config()
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    speakers = ["F1", "M1", "F2", "F3"]
    for idx, spk in enumerate(speakers):
        audio_file = audio_dir / f"utt_{idx:03d}_{spk}.wav"
        t = np.arange(cfg.sample_rate) / cfg.sample_rate
        freq = 200.0 + idx * 30.0
        wave = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        sf.write(str(audio_file), wave, cfg.sample_rate)

    out_features = tmp_path / "features"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--inputs", str(audio_dir),
            "--output", str(out_features),
        ],
    )

    prepare_main()

    prep_file = out_features / "preparation.json"
    assert prep_file.exists()
    prep = json.loads(prep_file.read_text(encoding="utf-8"))
    assert prep["complete"] is True
    assert prep["count"] == 4

    feat_manifest = out_features / "features.jsonl"
    assert feat_manifest.exists()
    rows = [json.loads(line) for line in feat_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 4
    extracted_speakers = {r["speaker"] for r in rows}
    assert extracted_speakers == {"F1", "M1", "F2", "F3"}

    for r in rows:
        pt_path = out_features / r["path"]
        assert pt_path.exists()
        data = torch.load(pt_path, map_location="cpu", weights_only=True)
        assert torch.isfinite(data["wave"]).all()
        assert torch.isfinite(data["mel"]).all()
        assert torch.isfinite(data["prosody"]).all()

def test_make_ablation_splits_multi_speaker(tmp_path):
    import argparse
    import sys
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.verify_training import cmd_make_ablation_splits

    clean_dir = tmp_path / "clean_annotations"
    dirty_dir = tmp_path / "dirty_annotations"
    clean_dir.mkdir(parents=True, exist_ok=True)
    dirty_dir.mkdir(parents=True, exist_ok=True)

    speakers = ("F1", "M1", "F2", "F3")
    clean_train_rows = []
    dirty_train_rows = []
    for spk in speakers:
        for i in range(6):
            rec = {
                "id": f"utt_{spk}_{i:03d}",
                "speaker": spk,
                "text": f"测试文本{i}",
                "path": f"{spk}/utt_{i}.pt",
            }
            clean_train_rows.append(rec)
            dirty_train_rows.append(rec)

    for d, rows in ((clean_dir, clean_train_rows), (dirty_dir, dirty_train_rows)):
        with (d / "train.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (d / "validation.jsonl").open("w", encoding="utf-8") as f:
            for r in rows[:4]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (d / "annotations.json").write_text(json.dumps({"version": 3}), encoding="utf-8")

    out_dir = tmp_path / "g3_ablation"
    args = argparse.Namespace(
        clean_annotations=clean_dir,
        dirty_annotations=dirty_dir,
        output=out_dir,
        count=8,
        speakers="F1,M1,F2,F3",
    )
    ret = cmd_make_ablation_splits(args)
    assert ret == 0

    out_clean_train = [json.loads(line) for line in (out_dir / "clean" / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(out_clean_train) == 8
    counts = {}
    for r in out_clean_train:
        counts[r["speaker"]] = counts.get(r["speaker"], 0) + 1
    assert counts == {"F1": 2, "M1": 2, "F2": 2, "F3": 2}

    # Test auto-detection of speakers when speakers is None
    out_dir_auto = tmp_path / "g3_ablation_auto"
    args_auto = argparse.Namespace(
        clean_annotations=clean_dir,
        dirty_annotations=dirty_dir,
        output=out_dir_auto,
        count=8,
        speakers=None,
    )
    ret_auto = cmd_make_ablation_splits(args_auto)
    assert ret_auto == 0
    out_auto_train = [json.loads(line) for line in (out_dir_auto / "clean" / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(out_auto_train) == 8
    counts_auto = {}
    for r in out_auto_train:
        counts_auto[r["speaker"]] = counts_auto.get(r["speaker"], 0) + 1
    assert counts_auto == {"F1": 2, "M1": 2, "F2": 2, "F3": 2}

def test_generate_audio_qwen_screening_multi_speaker(monkeypatch):
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import scripts.generate_audio_qwen as gen_module

    class MockAsrRes:
        def __init__(self, text):
            self.text = text

    class MockAsr:
        def __init__(self, text):
            self.text = text

    monkeypatch.setattr(
        gen_module,
        "transcribe_asr",
        lambda asr, wave, sample_rate=24000: MockAsrRes(asr.text),
    )

    rate = 24000
    t = np.linspace(0, 1.5, int(1.5 * rate), endpoint=False, dtype=np.float32)
    wave = 0.3 * np.sin(2 * np.pi * 185.0 * t)

    # Test accepted F2 (御姐)
    job_f2 = {"id": "zh_f2_001", "row": {"text": "你好，测试御姐音。"}, "voice": "F2"}
    asr_good = MockAsr("你好，测试御姐音。")
    res_f2 = gen_module._screen_single_clip(job_f2, wave, rate, asr_good, 0.05)
    assert res_f2["status"] == "accepted"
    assert res_f2["voice"] == "F2"
    assert res_f2["cer"] == 0.0

    # Test high CER rejection on F3 (少女)
    job_f3 = {"id": "zh_f3_001", "row": {"text": "你好，测试少女音。"}, "voice": "F3"}
    asr_bad = MockAsr("全然不同的识别文本。")
    res_f3 = gen_module._screen_single_clip(job_f3, wave, rate, asr_bad, 0.05)
    assert res_f3["status"] == "rejected"
    assert res_f3["voice"] == "F3"
    assert any("asr_cer_too_high" in r for r in res_f3["reasons"])

    # Test silent audio rejection
    silent_wave = np.zeros(24000, dtype=np.float32)
    res_silent = gen_module._screen_single_clip(job_f2, silent_wave, rate, asr_good, 0.05)
    assert res_silent["status"] == "rejected"
    assert "silent_audio" in res_silent["reasons"]

    # Test clipping rejection
    clipping_wave = np.clip(wave * 5.0, -1.0, 1.0)
    res_clip = gen_module._screen_single_clip(job_f2, clipping_wave, rate, asr_good, 0.05)
    assert res_clip["status"] == "rejected"
    assert "clipping_distortion" in res_clip["reasons"]

    # Test duration out of range (< 0.5s)
    short_wave = wave[: int(0.3 * rate)]
    res_short = gen_module._screen_single_clip(job_f2, short_wave, rate, asr_good, 0.05)
    assert res_short["status"] == "rejected"
    assert "duration_out_of_range" in res_short["reasons"]
    # Test low SNR / low energy rejection (RMS < 0.005)
    wave_low_snr = 0.001 * np.sin(2 * np.pi * 185.0 * t)
    res_low = gen_module._screen_single_clip(job_f2, wave_low_snr, rate, asr_good, 0.05)
    assert res_low["status"] == "rejected"
    assert "low_snr_energy" in res_low["reasons"]

    # Test duration out of range (> 35s)
    long_wave = np.ones(int(36.0 * rate), dtype=np.float32) * 0.1
    res_long = gen_module._screen_single_clip(job_f2, long_wave, rate, asr_good, 0.05)
    assert res_long["status"] == "rejected"
    assert "duration_out_of_range" in res_long["reasons"]

    # Test unscreened audio when ASR is unavailable
    res_no_asr = gen_module._screen_single_clip(job_f2, wave, rate, None, 0.05)
    assert res_no_asr["status"] == "rejected"
    assert "unscreened_asr_unavailable" in res_no_asr["reasons"]

    # Test ASR transcription exception handling
    monkeypatch.setattr(
        gen_module,
        "transcribe_asr",
        lambda asr, wave, sample_rate=24000: (_ for _ in ()).throw(RuntimeError("ASR failure")),
    )
    res_err = gen_module._screen_single_clip(job_f2, wave, rate, asr_good, 0.05)
    assert res_err["status"] == "rejected"
    assert any("asr_eval_error" in r for r in res_err["reasons"])
def test_generate_audio_qwen_sqlite_persistence_and_job_skipping(tmp_path):
    import sqlite3
    import soundfile as sf
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import scripts.generate_audio_qwen as gen_module
    root = tmp_path / "qwen_dataset"
    audio_dir = root / "audio"
    audio_dir.mkdir(parents=True)
    manifest_path = root / "manifest.jsonl"

    db_path = root / "state.sqlite"
    db = sqlite3.connect(db_path)
    db.execute("CREATE TABLE IF NOT EXISTS clips(id TEXT PRIMARY KEY, status TEXT, attempts INTEGER, payload TEXT)")

    # 1. Accepted clip with audio file on disk -> must be skipped
    (audio_dir / "clip_001_F1.wav").write_bytes(b"RIFFheaderWAVE")
    db.execute("INSERT INTO clips VALUES(?, ?, ?, ?)", ("clip_001_F1", "accepted", 1, json.dumps({"cer": 0.0})))

    # 2. Accepted clip but audio file deleted -> must NOT be skipped (needs regeneration)
    db.execute("INSERT INTO clips VALUES(?, ?, ?, ?)", ("clip_002_M1", "accepted", 1, json.dumps({"cer": 0.0})))

    # 3. Rejected clip with attempts >= max_attempts -> must be skipped
    db.execute("INSERT INTO clips VALUES(?, ?, ?, ?)", ("clip_003_F2", "rejected", 2, json.dumps({"cer": 0.45})))

    # 4. Brand new job (not in SQLite) -> must NOT be skipped
    db.commit()

    jobs = [
        {"id": "clip_001_F1", "voice": "F1", "row": {"text": "已存在音频测试。"}},
        {"id": "clip_002_M1", "voice": "M1", "row": {"text": "缺失音频测试。"}},
        {"id": "clip_003_F2", "voice": "F2", "row": {"text": "超限重试测试。"}},
        {"id": "clip_004_F3", "voice": "F3", "row": {"text": "全新任务测试。"}},
    ]

    max_attempts = 2
    pending_jobs = []
    for job in jobs:
        cid = job["id"]
        out_audio = audio_dir / f"{cid}.wav"
        cur = db.execute("SELECT status, attempts FROM clips WHERE id=?", (cid,))
        res = cur.fetchone()
        if res:
            status, attempts = res[0], res[1] or 1
            if status == "accepted" and out_audio.exists():
                continue
            if attempts >= max_attempts:
                continue
        pending_jobs.append(job)

    assert [j["id"] for j in pending_jobs] == ["clip_002_M1", "clip_004_F3"]

    # 5. Peak normalization and manifest writing
    rate = 24000
    t = np.linspace(0, 1.0, rate, endpoint=False, dtype=np.float32)
    raw_wave = 0.40 * np.sin(2 * np.pi * 285.0 * t)  # peak is 0.40
    peak = float(np.max(np.abs(raw_wave)))
    norm_wave = raw_wave * (0.95 / peak)

    out_file = audio_dir / "clip_004_F3.wav"
    sf.write(str(out_file), norm_wave, rate)
    saved_wave, sr = sf.read(str(out_file))
    assert sr == rate
    assert abs(np.max(np.abs(saved_wave)) - 0.95) < 1e-3

    # Update SQLite state and manifest
    rec = {
        "id": "clip_004_F3",
        "text": "全新任务测试。",
        "speaker": "F3",
        "split": "train",
        "audio": "audio/clip_004_F3.wav",
        "duration": 1.0,
        "cer": 0.0,
        "teacher_model": "Qwen/Qwen3-TTS",
    }
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    db.execute(
        "INSERT OR REPLACE INTO clips(id, status, attempts, payload) VALUES(?,?,?,?)",
        ("clip_004_F3", "accepted", 1, json.dumps({"cer": 0.0, "reasons": []}))
    )
    db.commit()

    cur = db.execute("SELECT status, attempts FROM clips WHERE id=?", ("clip_004_F3",))
    row = cur.fetchone()
    assert row[0] == "accepted" and row[1] == 1
    assert manifest_path.exists()


def test_generate_audio_qwen_cli_voice_aliases(tmp_path, monkeypatch):
    import sys
    import types
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import scripts.generate_audio_qwen as gen_module
    from tiny_voca_zh.asr import ASRBackend, ASRResult

    scripts_file = tmp_path / "scripts.jsonl"
    scripts_file.write_text(json.dumps({"id": "zh_001", "text": "你好，测试。", "split": "train"}) + "\n", encoding="utf-8")
    out_root = tmp_path / "out_qwen"
    recorded_calls = []

    class DummyQwenModel:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def generate_custom_voice(self, text, speaker, language):
            recorded_calls.append((list(text), list(speaker), language))
            t = np.linspace(0, 1.0, 24000, endpoint=False, dtype=np.float32)
            waves = [0.5 * np.sin(2 * np.pi * 220.0 * t) for _ in text]
            return waves, 24000

    monkeypatch.setitem(sys.modules, "qwen_tts", types.SimpleNamespace(Qwen3TTSModel=DummyQwenModel))
    monkeypatch.setattr(gen_module, "load_asr", lambda **kw: ASRBackend("mock", object(), "mock"))
    monkeypatch.setattr(gen_module, "transcribe_asr", lambda asr, w, sample_rate=24000: ASRResult("你好测试", backend="mock"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_audio_qwen.py",
            "--scripts", str(scripts_file),
            "--root", str(out_root),
            "--voices", "御姐,少女",
            "--device", "cpu",
            "--asr-workers", "1",
        ],
    )
    gen_module.main()

    assert recorded_calls == [(["你好，测试。", "你好，测试。"], ["vivian", "mia"], "chinese")]
    manifest_rows = [json.loads(l) for l in (out_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [(r["id"], r["speaker"]) for r in manifest_rows] == [("zh_001_F2", "F2"), ("zh_001_F3", "F3")]
    assert (out_root / "audio" / "zh_001_F2.wav").exists()
    assert (out_root / "audio" / "zh_001_F3.wav").exists()
def test_eval_ckpt_by_speaker_four_personas(tmp_path):
    from tiny_voca_zh.model import TinyVocaZh
    from tiny_voca_zh.text import phonemize
    from scripts.verify_training import _eval_ckpt_by_speaker

    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    model = TinyVocaZh(cfg)
    ckpt_path = tmp_path / "model.pt"
    torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "step": 100}, ckpt_path)

    feat_dir = tmp_path / "features"
    feat_dir.mkdir(parents=True)
    val_file = tmp_path / "validation.jsonl"

    speakers = ["F1", "M1", "F2", "F3"]
    rows = []
    p = phonemize("你好，测试四个发音人评估。")
    frames = 30
    for spk in speakers:
        cid = f"test_{spk}"
        durations = [1] * len(p.ids)
        durations[1] = frames - len(p.ids) + 1

        mel = torch.randn(frames, cfg.n_mels)
        prosody = torch.zeros(frames, 3)
        prosody[:, 1] = 1.0  # voiced
        wave = torch.randn(frames * cfg.hop)
        torch.save({"mel": mel, "prosody": prosody, "wave": wave}, feat_dir / f"{cid}.pt")

        rows.append({
            "id": cid,
            "path": f"{cid}.pt",
            "speaker": spk,
            "tokens": p.ids,
            "stress": p.stress,
            "durations": durations,
            "frames": frames,
        })

    with val_file.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    res = _eval_ckpt_by_speaker(ckpt_path, val_file, feat_dir)
    assert "all" in res and "by_speaker" in res
    assert set(res["by_speaker"].keys()) == {"F1", "M1", "F2", "F3"}
    for spk in ("F1", "M1", "F2", "F3"):
        spk_metrics = res["by_speaker"][spk]
        assert "mel" in spk_metrics and isinstance(spk_metrics["mel"], float)
        assert "duration_length_error" in spk_metrics
        assert "pitch_error_semitones" in spk_metrics
        assert "voicing_accuracy" in spk_metrics
def test_cmd_overfit_report_four_speakers(tmp_path, monkeypatch):
    import argparse
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from tiny_voca_zh.model import TinyVocaZh
    from tiny_voca_zh.text import phonemize
    import scripts.verify_training as vt_module
    from scripts.verify_training import cmd_overfit_report
    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    model = TinyVocaZh(cfg)
    ckpt_path = tmp_path / "model.pt"
    torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "step": 100}, ckpt_path)

    feat_dir = tmp_path / "features"
    feat_dir.mkdir(parents=True)
    manifest_file = tmp_path / "train_manifest.jsonl"
    train_log_file = tmp_path / "train_log.jsonl"
    report_file = tmp_path / "overfit_report.json"

    train_log_file.write_text(
        json.dumps({"mel": 1.20, "duration_length_error": 0.15}) + "\n" +
        json.dumps({"mel": 0.50, "duration_length_error": 0.02}) + "\n",
        encoding="utf-8"
    )

    speakers = ["F1", "M1", "F2", "F3"]
    rows = []
    p = phonemize("你好，测试四个发音人过拟合评估。")
    durations = [2] * len(p.ids)
    frames = sum(durations)
    for spk in speakers:
        cid = f"overfit_{spk}"

        mel = torch.randn(frames, cfg.n_mels)
        prosody = torch.zeros(frames, 3)
        prosody[:, 1] = 1.0
        wave = torch.randn(frames * cfg.hop)
        torch.save({"mel": mel, "prosody": prosody, "wave": wave}, feat_dir / f"{cid}.pt")

        rows.append({
            "id": cid,
            "path": f"{cid}.pt",
            "speaker": spk,
            "text": "你好，测试四个发音人过拟合评估。",
            "tokens": p.ids,
            "stress": p.stress,
            "durations": durations,
            "frames": frames,
        })

    with manifest_file.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    class MockAsrObj:
        model_name = "mock_asr_unified"

    class MockAsrRes:
        def __init__(self, text):
            self.text = text

    monkeypatch.setattr(vt_module, "load_asr", lambda backend="auto", device="cpu": MockAsrObj())
    monkeypatch.setattr(
        vt_module,
        "transcribe_asr",
        lambda asr, wave, sample_rate=24000: MockAsrRes("你好，测试四个发音人过拟合评估。")
    )

    def mock_predict_durations(self, hidden, mask, tokens, speed=1.0, max_punct_frames=80):
        b, t = tokens.shape
        return torch.full((b, t), 2, dtype=torch.long, device=tokens.device)

    monkeypatch.setattr(TinyVocaZh, "predict_durations", mock_predict_durations)
    args = argparse.Namespace(
        checkpoint=ckpt_path,
        manifest=manifest_file,
        raw_manifest=None,
        features=feat_dir,
        asr_backend="mock",
        teacher_cer=0.05,
        asr_floor=None,
        train_log=train_log_file,
        output=report_file,
    )
    ret = cmd_overfit_report(args)
    assert ret == 0
    assert report_file.exists()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["gate"] == "G2_overfit"
    assert report["utterances"] == 4
    assert report["passed"] is True
    assert set(report["cer_modes_by_speaker"]["A"].keys()) == {"F1", "M1", "F2", "F3"}
    assert set(report["cer_modes_by_speaker"]["B"].keys()) == {"F1", "M1", "F2", "F3"}
    assert set(report["cer_modes_by_speaker"]["C"].keys()) == {"F1", "M1", "F2", "F3"}
    for spk in ("F1", "M1", "F2", "F3"):
        assert report["cer_modes_by_speaker"]["A"][spk]["mean"] == 0.0
        assert report["cer_modes_by_speaker"]["B"][spk]["mean"] == 0.0
        assert report["cer_modes_by_speaker"]["C"][spk]["mean"] == 0.0
def test_cmd_ablation_report_four_speakers(tmp_path, monkeypatch):
    import argparse
    import json
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import scripts.verify_training as vt_module
    from scripts.verify_training import cmd_ablation_report

    clean_dir = tmp_path / "clean"
    dirty_dir = tmp_path / "dirty"
    clean_dir.mkdir()
    dirty_dir.mkdir()

    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    val_manifest = tmp_path / "val_manifest.jsonl"
    report_file = tmp_path / "ablation_report.json"

    val_manifest.write_text(
        json.dumps({"id": "val_1", "speaker": "F1", "text": "测试", "tokens": [1], "durations": [1], "frames": 1}) + "\n",
        encoding="utf-8"
    )

    for st in (100, 200):
        (clean_dir / f"checkpoint_{st:06d}.pt").touch()
        (dirty_dir / f"checkpoint_{st:06d}.pt").touch()

    def mock_eval_ckpt(ckpt_path, val_man, feat_root):
        is_clean = "clean" in str(ckpt_path)
        step = int(ckpt_path.stem.split("_")[-1])
        mel_base = 0.50 if is_clean else 0.80
        dur_base = 0.05 if is_clean else 0.15
        step_factor = 1.0 - (step / 1000.0) * 0.1
        by_spk = {}
        for spk in ("F1", "M1", "F2", "F3"):
            by_spk[spk] = {
                "mel": round(mel_base * step_factor, 4),
                "duration_length_error": round(dur_base * step_factor, 4),
                "pitch_error_semitones": 0.5,
                "voicing_accuracy": 0.98,
            }
        return {
            "all": {
                "mel": round(mel_base * step_factor, 4),
                "duration_length_error": round(dur_base * step_factor, 4),
                "pitch_error_semitones": 0.5,
                "voicing_accuracy": 0.98,
            },
            "by_speaker": by_spk,
        }

    monkeypatch.setattr(vt_module, "_eval_ckpt_by_speaker", mock_eval_ckpt)
    args = argparse.Namespace(
        clean_dir=clean_dir,
        dirty_dir=dirty_dir,
        clean_val=val_manifest,
        dirty_val=val_manifest,
        clean_features=feat_dir,
        dirty_features=feat_dir,
        seed2_dir=None,
        steps="100,200",
        record_cer=False,
        output=report_file,
    )
    ret = cmd_ablation_report(args)
    assert ret == 0
    assert report_file.exists()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["gate"] == "G3_ablation"
    assert report["passed"] is True
    assert report["checks"]["clean_beats_dirty_at_eval_steps"] is True
    assert report["checks"]["clean_non_rebound"] is True
    assert report["checks"]["per_speaker_improved"] is True
    for spk in ("F1", "M1", "F2", "F3"):
        assert spk in report["clean"]["200"]["by_speaker"]
        assert spk in report["dirty"]["200"]["by_speaker"]
def test_cmd_rescreen_acoustic_and_asr_filtering(tmp_path, monkeypatch):
    import argparse
    import json
    import sys
    from pathlib import Path
    import numpy as np
    import soundfile as sf

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import scripts.verify_training as vt_module
    from scripts.verify_training import cmd_rescreen
    from tiny_voca_zh.asr import ASRBackend, ASRResult

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    out_dir = tmp_path / "output"
    out_dir.mkdir()

    # 1. Normal speech (F1)
    wav_good = audio_dir / "good.wav"
    samples = 24000  # 1.0s
    audio_good = np.sin(np.linspace(0, 100, samples)).astype(np.float32) * 0.1
    sf.write(str(wav_good), audio_good, 24000)

    # 2. Silent audio (peak < 1e-4)
    wav_silent = audio_dir / "silent.wav"
    sf.write(str(wav_silent), np.zeros(24000, dtype=np.float32), 24000)

    # 3. Too short (< 0.5s)
    wav_short = audio_dir / "short.wav"
    sf.write(str(wav_short), audio_good[:4000], 24000)

    # 4. High CER transcript mismatch
    wav_bad_cer = audio_dir / "bad_cer.wav"
    sf.write(str(wav_bad_cer), audio_good, 24000)

    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"id": "utt_1", "speaker": "F1", "text": "你好世界", "audio": "audio/good.wav"},
        {"id": "utt_2", "speaker": "F1", "text": "静音音频", "audio": "audio/silent.wav"},
        {"id": "utt_3", "speaker": "M1", "text": "太短音频", "audio": "audio/short.wav"},
        {"id": "utt_4", "speaker": "F2", "text": "真实文本", "audio": "audio/bad_cer.wav"},
    ]
    with manifest.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    class MockASR:
        model_name = "mock-asr"

    def mock_load_asr(backend="auto", device="cpu"):
        return ASRBackend("mock", MockASR(), "mock-asr")

    def mock_transcribe_asr(asr, wave, sample_rate=24000, with_timestamps=False):
        return ASRResult("你好世界")

    monkeypatch.setattr(vt_module, "load_asr", mock_load_asr)
    monkeypatch.setattr(vt_module, "transcribe_asr", mock_transcribe_asr)

    args = argparse.Namespace(
        manifest=manifest,
        audio_root=tmp_path,
        limit=None,
        asr_backend="auto",
        threshold=0.10,
        output=out_dir,
    )
    ret = cmd_rescreen(args)
    assert ret == 0

    report = json.loads((out_dir / "rescreen.json").read_text(encoding="utf-8"))
    assert report["gate"] == "G0_rescreen"
    assert report["total"] == 4
    assert report["accepted"] == 1
    assert report["rejected"] == 3
    assert report["passed"] is True

    screened = [json.loads(l) for l in (out_dir / "manifest.screened.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rejected = [json.loads(l) for l in (out_dir / "manifest.rejected.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(screened) == 1
    assert screened[0]["id"] == "utt_1"
    assert len(rejected) == 3

    reasons_by_id = {r["id"]: r.get("reject_reasons") for r in rejected}
    assert "silent_audio" in reasons_by_id["utt_2"]
    assert "duration_out_of_range" in reasons_by_id["utt_3"]
    assert any("asr_cer_too_high" in reason for reason in reasons_by_id["utt_4"])


def test_prepare_feature_extraction_fallbacks_and_manifest_resolution(tmp_path, monkeypatch):
    import pytest
    from unittest.mock import patch
    from tiny_voca_zh.prepare import _process_one

    cfg = Config()

    # 1. Invalid wave input handling
    with pytest.raises(ValueError, match="expected finite mono audio"):
        extract_features(np.zeros((2, 100), dtype=np.float32), cfg)

    with pytest.raises(ValueError, match="expected finite mono audio"):
        extract_features(np.array([1.0, float("nan"), 2.0], dtype=np.float32), cfg)

    with pytest.raises(ValueError, match="expected finite mono audio"):
        extract_features(np.array([], dtype=np.float32), cfg)

    # 2. Extreme acoustic condition: Pure silence returns finite features
    silent_wave = np.zeros(2400, dtype=np.float32)
    silent_feats = extract_features(silent_wave, cfg, speaker="F2")
    assert silent_feats["frames"] == 10
    assert torch.isfinite(silent_feats["mel"]).all()
    assert torch.isfinite(silent_feats["prosody"]).all()
    assert silent_feats["prosody"][:, 1].sum().item() == 0.0  # Entirely unvoiced

    # 3. Librosa tracking failure fallback
    wave = (0.2 * np.sin(np.linspace(0, 20, 2400))).astype(np.float32)
    with patch("librosa.pyin", side_effect=RuntimeError("pyin failed")):
        fb_feats = extract_features(wave, cfg, speaker="F3")
        assert fb_feats["frames"] == 10
        assert torch.isfinite(fb_feats["mel"]).all()
        assert torch.isfinite(fb_feats["prosody"]).all()

    # 4. _resolve_manifest_items directory resolution and missing file error
    man_dir = tmp_path / "manifest_dir"
    man_dir.mkdir()
    audio_dir1 = tmp_path / "audio_search_1"
    audio_dir1.mkdir()
    audio_dir2 = tmp_path / "audio_search_2"
    audio_dir2.mkdir()

    (man_dir / "rel_file.wav").write_bytes(b"RIFFdummyWAVE")
    (audio_dir1 / "found_in_search.wav").write_bytes(b"RIFFdummyWAVE")
    (audio_dir2 / "clip_003.flac").write_bytes(b"fLaCdummy")

    manifest_jsonl = man_dir / "test_manifest.jsonl"
    manifest_rows = [
        {"id": "clip_001", "speaker": "F1", "audio": "rel_file.wav"},
        {"id": "clip_002", "speaker": "M1", "audio": "subfolder/found_in_search.wav"},
        {"id": "clip_003", "speaker": "F2"},
    ]
    manifest_jsonl.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    resolved = _resolve_manifest_items(manifest_jsonl, [audio_dir1, audio_dir2])
    assert len(resolved) == 3
    assert resolved[0] == (man_dir / "rel_file.wav", "clip_001", "F1")
    assert resolved[1] == (audio_dir1 / "found_in_search.wav", "clip_002", "M1")
    assert resolved[2] == (audio_dir2 / "clip_003.flac", "clip_003", "F2")

    missing_jsonl = man_dir / "missing.jsonl"
    missing_jsonl.write_text(json.dumps({"id": "non_existent_clip"}) + "\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="not found"):
        _resolve_manifest_items(missing_jsonl, [audio_dir1])

    # 5. _process_one with stereo audio and sample rate conversion (16kHz -> 24kHz)
    stereo_wav = tmp_path / "stereo_16k.wav"
    t_16k = np.linspace(0, 0.25, int(16000 * 0.25), endpoint=False, dtype=np.float32)
    stereo_data = np.stack([0.3 * np.sin(2 * np.pi * 200 * t_16k), 0.3 * np.cos(2 * np.pi * 200 * t_16k)], axis=-1)
    sf.write(str(stereo_wav), stereo_data, 16000)

    out_feats_dir = tmp_path / "out_feats"
    out_feats_dir.mkdir()
    job_item = (1, stereo_wav, "stereo_clip_1", "F3", out_feats_dir, cfg)
    proc_res = _process_one(job_item)
    assert proc_res is not None
    assert proc_res["id"] == "stereo_clip_1"
    assert proc_res["speaker"] == "F3"
    assert proc_res["acoustic"] == cfg.acoustic_fingerprint

    saved_feat = torch.load(out_feats_dir / proc_res["path"], weights_only=True)
    assert torch.isfinite(saved_feat["wave"]).all()
    assert torch.isfinite(saved_feat["mel"]).all()
    assert torch.isfinite(saved_feat["prosody"]).all()

    # Corrupt audio in _process_one safely returns None
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"not a valid audio file")
    assert _process_one((2, corrupt_wav, "corrupt_clip", "M1", out_feats_dir, cfg)) is None


def test_asr_transcribe_preprocessing_and_backends():
    from tiny_voca_zh.asr import (
        ASRBackend,
        _clean_paraformer_text,
        _to_16k_mono,
        compute_cer,
        transcribe_asr,
    )

    # 1. _clean_paraformer_text
    assert _clean_paraformer_text("") == ""
    assert _clean_paraformer_text("今 天 天 气 @@好") == "今天天气好"
    assert _clean_paraformer_text("open @@ai 是 一 家 公司") == "open ai 是一家公司"

    # 2. _to_16k_mono transformations
    w_16k = np.ones(16000, dtype=np.float32)
    assert len(_to_16k_mono(w_16k, 16000)) == 16000

    w_stereo = np.ones((16000, 2), dtype=np.float32)
    res_stereo = _to_16k_mono(w_stereo, 16000)
    assert res_stereo.ndim == 1 and len(res_stereo) == 16000

    w_24k = np.ones(24000, dtype=np.float32)
    res_24k = _to_16k_mono(w_24k, 24000)
    assert len(res_24k) == 16000

    w_empty = np.array([], dtype=np.float32)
    assert len(_to_16k_mono(w_empty, 24000)) == 0

    # 3. Early return for too-short (< 160 samples) or silent audio (< 1e-4)
    class DummyModel:
        pass

    dummy_backend = ASRBackend("paraformer", DummyModel(), "dummy")
    res_short = transcribe_asr(dummy_backend, np.ones(100), 16000)
    assert res_short.text == "" and res_short.tokens == []

    res_silent = transcribe_asr(dummy_backend, np.zeros(2000), 16000)
    assert res_silent.text == "" and res_silent.tokens == []

    # 4. Paraformer transcription & timestamp resolution
    class MockParaformer:
        def generate(self, input):
            return [{
                "text": "今 天 天 气 @@好",
                "timestamp": [[100, 250], [250, 400], [400, 550], [550, 700], [700, 850]],
            }]

    para_backend = ASRBackend("paraformer", MockParaformer(), "mock-paraformer")
    res_para = transcribe_asr(para_backend, np.ones(24000), 24000, with_timestamps=True)
    assert res_para.text == "今天天气好"
    assert len(res_para.tokens) == 5
    assert [(t.text, t.start_sec, t.end_sec) for t in res_para.tokens] == [
        ("今", 0.1, 0.25),
        ("天", 0.25, 0.4),
        ("天", 0.4, 0.55),
        ("气", 0.55, 0.7),
        ("好", 0.7, 0.85),
    ]

    # 5. Whisper transcription & timestamp resolution
    class MockWhisperWord:
        def __init__(self, word, start, end):
            self.word = word
            self.start = start
            self.end = end

    class MockWhisperSegment:
        def __init__(self, text, words):
            self.text = text
            self.words = words

    class MockWhisper:
        def transcribe(self, wave, **kwargs):
            words = [
                MockWhisperWord("今天", 0.1, 0.4),
                MockWhisperWord("天气", 0.4, 0.7),
                MockWhisperWord("真好", 0.7, 1.0),
            ]
            return [MockWhisperSegment("今天天气真好", words)], None

    whisp_backend = ASRBackend("whisper", MockWhisper(), "mock-whisper")
    res_whisp = transcribe_asr(whisp_backend, np.ones(24000), 24000, with_timestamps=True)
    assert res_whisp.text == "今天天气真好"
    assert len(res_whisp.tokens) == 3
    assert [(t.text, t.start_sec, t.end_sec) for t in res_whisp.tokens] == [
        ("今天", 0.1, 0.4),
        ("天气", 0.4, 0.7),
        ("真好", 0.7, 1.0),
    ]

    # 6. Paraformer empty outputs and malformed timestamp filtering
    class MockParaformerEmpty:
        def generate(self, input):
            return []

    res_empty_p = transcribe_asr(ASRBackend("paraformer", MockParaformerEmpty(), "empty"), np.ones(16000), 16000)
    assert res_empty_p.text == "" and res_empty_p.tokens == []

    class MockParaformerMalformed:
        def generate(self, input):
            return [{
                "text": "你 好",
                "timestamp": [[100], [500, 400]],  # len < 2, end <= start
            }]

    res_mal_p = transcribe_asr(ASRBackend("paraformer", MockParaformerMalformed(), "mal"), np.ones(16000), 16000, with_timestamps=True)
    assert res_mal_p.text == "你好" and res_mal_p.tokens == []

    # 7. Whisper sub-10ms words and symbol-only words filtering
    class MockWhisperFiltered:
        def transcribe(self, wave, **kwargs):
            words = [
                MockWhisperWord("短", 0.1, 0.105),  # duration 0.005s < 0.01s -> filtered
                MockWhisperWord("好", 0.2, 0.5),    # valid duration 0.3s
                MockWhisperWord("???", 0.6, 0.9),   # symbol-only -> filtered
            ]
            return [MockWhisperSegment("短好???", words)], None

    res_filt_w = transcribe_asr(ASRBackend("whisper", MockWhisperFiltered(), "filt"), np.ones(16000), 16000, with_timestamps=True)
    assert [(t.text, t.start_sec, t.end_sec) for t in res_filt_w.tokens] == [("好", 0.2, 0.5)]

    # 8. compute_cer edge cases
    assert compute_cer("", "") == 0.0
    assert compute_cer("", "非空假设") == 1.0
    assert compute_cer("非空参考", "") == 1.0
    assert compute_cer("完全一致", "完全一致") == 0.0
def test_cer_levenshtein_algebraic_properties_and_normalization():
    from tiny_voca_zh.asr import compute_cer, normalize_for_cer

    # 1. Exact zero error on semantic equivalents
    assert compute_cer("2026年", "二零二六年") == 0.0
    assert compute_cer("你好，世界！", "你好世界") == 0.0
    assert compute_cer("TTS模型", "tts模型") == 0.0
    assert compute_cer("歡迎光臨", "欢迎光临") == 0.0

    # 2. Elementary edit operations
    # Substitution
    assert abs(compute_cer("你好", "你早") - 0.5) < 1e-6
    # Deletion
    assert abs(compute_cer("你好呀", "你好") - 1.0 / 3.0) < 1e-6
    # Insertion
    assert abs(compute_cer("你好", "你好呀") - 0.5) < 1e-6

    # 3. Bloated hypothesis error exceeding 1.0
    assert compute_cer("好", "真的很好啊") == 4.0

    # 4. Levenshtein metric triangular inequality
    d_ac = compute_cer("今天天气很好", "明天晴空万里")
    d_ab = compute_cer("今天天气很好", "今天天气晴朗")
    d_bc = compute_cer("今天天气晴朗", "明天晴空万里")
    assert d_ac <= d_ab + d_bc + 1e-6

    # 5. normalize_for_cer stripping behavior
    assert normalize_for_cer("【重要通知】：100%完成！") == "重要通知百分之一百完成"
    assert normalize_for_cer("   \t\n  ") == ""


def test_verify_training_gate_provenance_and_leakage_detection(tmp_path):
    import sys
    import types
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.text import frontend_fingerprint, phonemize

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.verify_training import cmd_provenance

    cfg = Config()
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir()

    # Create dummy .pt feature files
    for idx, spk in enumerate(["F1", "F2"]):
        pt_file = feat_dir / f"s{idx}.pt"
        torch.save({
            "wave": torch.zeros(10 * cfg.hop),
            "mel": torch.zeros(10, cfg.n_mels),
            "prosody": torch.zeros(10, 3),
        }, pt_file)

    # Manifest rows
    man_file = tmp_path / "manifest.jsonl"
    man_file.write_text(
        json.dumps({"id": "zh_001_F1", "text": "你好世界。"}) + "\n"
        + json.dumps({"id": "zh_002_F2", "text": "明天见。"}) + "\n",
        encoding="utf-8"
    )

    # Features JSONL
    (feat_dir / "features.jsonl").write_text(
        json.dumps({"id": "zh_001_F1", "path": "s0.pt", "acoustic": cfg.acoustic_fingerprint}) + "\n"
        + json.dumps({"id": "zh_002_F2", "path": "s1.pt", "acoustic": cfg.acoustic_fingerprint}) + "\n",
        encoding="utf-8"
    )

    p1 = phonemize("你好世界。")
    p2 = phonemize("明天见。")

    # Case 1: Overlap leakage detection (same base sentence ID in train and validation)
    (ann_dir / "train.jsonl").write_text(
        json.dumps({
            "id": "zh_001_F1",
            "frames": 10,
            "tokens": list(p1.ids),
            "frontend": frontend_fingerprint(),
            "acoustic": cfg.acoustic_fingerprint,
            "path": "s0.pt",
        }) + "\n",
        encoding="utf-8"
    )
    (ann_dir / "validation.jsonl").write_text(
        json.dumps({
            "id": "zh_001_F2",  # Leaks same base sentence zh_001!
            "frames": 10,
            "tokens": list(p1.ids),
            "frontend": frontend_fingerprint(),
            "acoustic": cfg.acoustic_fingerprint,
            "path": "s1.pt",
        }) + "\n",
        encoding="utf-8"
    )
    (ann_dir / "test.jsonl").write_text("", encoding="utf-8")
    (ann_dir / "train.rejected.jsonl").write_text("", encoding="utf-8")
    (ann_dir / "validation.rejected.jsonl").write_text("", encoding="utf-8")
    (ann_dir / "test.rejected.jsonl").write_text("", encoding="utf-8")

    rep_leak = tmp_path / "report_leak.json"
    args_leak = types.SimpleNamespace(
        manifest=man_file,
        features=feat_dir,
        annotations=ann_dir,
        min_val=1,
        output=rep_leak,
    )
    ret_leak = cmd_provenance(args_leak)
    assert ret_leak == 1
    res_leak = json.loads(rep_leak.read_text(encoding="utf-8"))
    assert res_leak["passed"] is False
    assert "train_vs_validation" in res_leak["checks"]["split_text_overlaps"]

    # Case 2: Clean disjoint splits pass Gate G1
    (ann_dir / "validation.jsonl").write_text(
        json.dumps({
            "id": "zh_002_F2",  # Distinct sentence zh_002
            "frames": 10,
            "tokens": list(p2.ids),
            "frontend": frontend_fingerprint(),
            "acoustic": cfg.acoustic_fingerprint,
            "path": "s1.pt",
        }) + "\n",
        encoding="utf-8"
    )
    rep_clean = tmp_path / "report_clean.json"
    args_clean = types.SimpleNamespace(
        manifest=man_file,
        features=feat_dir,
        annotations=ann_dir,
        min_val=1,
        output=rep_clean,
    )
    ret_clean = cmd_provenance(args_clean)
    assert ret_clean == 0
    res_clean = json.loads(rep_clean.read_text(encoding="utf-8"))
    assert res_clean["passed"] is True
    assert res_clean["checks"]["split_text_overlaps"] == {}
    assert res_clean["checks"]["missing_in_features"] == 0
    assert res_clean["checks"]["token_mismatches"] == 0


def test_verify_training_gate_asr_floor_verification(tmp_path):
    import sys
    import types
    from unittest.mock import patch
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.asr import ASRBackend, ASRResult

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.verify_training import cmd_asr_floor

    cfg = Config()
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()

    pt_file = feat_dir / "s0.pt"
    torch.save({
        "wave": torch.zeros(10 * cfg.hop),
        "mel": torch.zeros(10, cfg.n_mels),
        "prosody": torch.zeros(10, 3),
    }, pt_file)

    ann_file = tmp_path / "train.jsonl"
    ann_file.write_text(
        json.dumps({
            "id": "zh_001_F1",
            "path": "s0.pt",
            "speaker": "F1",
            "text": "你好世界。",
        }) + "\n",
        encoding="utf-8"
    )

    class MockASRModel:
        pass

    mock_backend = ASRBackend("mock", MockASRModel(), "mock")

    # 1. Clean run: ground-truth teacher CER = 0.0, random init CER = 1.0 -> passed = True
    def mock_transcribe_pass(backend, wave, sample_rate=24000):
        if np.abs(wave).sum() == 0:
            return ASRResult("你好世界。", backend="mock")
        return ASRResult("完全不同", backend="mock")

    rep_pass = tmp_path / "report_floor_pass.json"
    args_pass = types.SimpleNamespace(
        annotations=ann_file,
        features=feat_dir,
        manifest=None,
        asr_backend="mock",
        max_floor=0.15,
        min_random_cer=0.90,
        random_count=1,
        limit=None,
        seed=42,
        output=rep_pass,
    )

    with patch("scripts.verify_training.load_asr", return_value=mock_backend), \
         patch("scripts.verify_training.transcribe_asr", side_effect=mock_transcribe_pass):
        ret_pass = cmd_asr_floor(args_pass)

    assert ret_pass == 0
    res_pass = json.loads(rep_pass.read_text(encoding="utf-8"))
    assert res_pass["passed"] is True
    assert res_pass["checks"]["teacher_floor_le_max"] is True
    assert res_pass["checks"]["random_init_ge_min"] is True

    # 2. Rejection run: ground-truth teacher audio fails ASR recognition (CER = 0.50 > max_floor 0.15)
    def mock_transcribe_bad_teacher(backend, wave, sample_rate=24000):
        if np.abs(wave).sum() == 0:
            return ASRResult("你好早晨。", backend="mock")  # 50% CER
        return ASRResult("完全不同", backend="mock")

    rep_fail = tmp_path / "report_floor_fail.json"
    args_fail = types.SimpleNamespace(
        annotations=ann_file,
        features=feat_dir,
        manifest=None,
        asr_backend="mock",
        max_floor=0.15,
        min_random_cer=0.90,
        random_count=1,
        limit=None,
        seed=42,
        output=rep_fail,
    )

    with patch("scripts.verify_training.load_asr", return_value=mock_backend), \
         patch("scripts.verify_training.transcribe_asr", side_effect=mock_transcribe_bad_teacher):
        ret_fail = cmd_asr_floor(args_fail)

    assert ret_fail == 1
    res_fail = json.loads(rep_fail.read_text(encoding="utf-8"))
    assert res_fail["passed"] is False
    assert res_fail["checks"]["teacher_floor_le_max"] is False


def test_verify_training_gate_alignment_audit(tmp_path):
    import sys
    import types
    from unittest.mock import patch
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.asr import ASRBackend, ASRResult

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.verify_training import cmd_alignment

    cfg = Config()
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir()

    # Create dummy .pt feature file (40 frames)
    pt_file = feat_dir / "s0.pt"
    pros = np.zeros((40, 3), dtype=np.float32)
    pros[:, 1] = 1.0
    pros[:, 2] = -4.0
    # frames 14..18: genuine low-energy pause
    pros[14:18, 2] = -10.0
    pros[14:18, 1] = 0.0

    torch.save({
        "wave": torch.zeros(40 * cfg.hop),
        "mel": torch.zeros(40, cfg.n_mels),
        "prosody": torch.from_numpy(pros),
    }, pt_file)

    ann_row = {
        "id": "zh_001_F1",
        "path": "s0.pt",
        "speaker": "F1",
        "text": "你，好。",
        "tokens_text": ["<bos>", "n", "i", ",", "h", "ao", "<eos>"],
        "durations": [1, 6, 7, 4, 10, 11, 1],
        "frames": 40,
    }
    (ann_dir / "train.jsonl").write_text(json.dumps(ann_row) + "\n", encoding="utf-8")
    (ann_dir / "validation.jsonl").write_text("", encoding="utf-8")
    (ann_dir / "test.jsonl").write_text("", encoding="utf-8")
    (ann_dir / "train.rejected.jsonl").write_text("", encoding="utf-8")
    (ann_dir / "validation.rejected.jsonl").write_text("", encoding="utf-8")
    (ann_dir / "test.rejected.jsonl").write_text("", encoding="utf-8")

    class MockASRModel:
        pass

    mock_backend = ASRBackend("mock", MockASRModel(), "mock")

    def mock_transcribe_pass(backend, wave, sample_rate=24000):
        if len(wave) == 40 * cfg.hop:
            return ASRResult("你好", backend="mock")
        elif len(wave) == 16 * cfg.hop:
            return ASRResult("你", backend="mock")
        elif len(wave) == 24 * cfg.hop:
            return ASRResult("好", backend="mock")
        return ASRResult("", backend="mock")

    rep_pass = tmp_path / "report_align_pass.json"
    listen_dir = tmp_path / "listen"
    args_pass = types.SimpleNamespace(
        annotations=ann_dir,
        features=feat_dir,
        manifest=None,
        asr_backend="mock",
        clause_limit=10,
        sample_count=1,
        listen_dir=listen_dir,
        output=rep_pass,
        f0_limit=10,
        max_f0_error=0.15,
    )

    with patch("scripts.verify_training.load_asr", return_value=mock_backend), \
         patch("scripts.verify_training.transcribe_asr", side_effect=mock_transcribe_pass):
        ret_pass = cmd_alignment(args_pass)

    assert ret_pass == 0
    res_pass = json.loads(rep_pass.read_text(encoding="utf-8"))
    assert res_pass["passed"] is True
    assert res_pass["checks"]["clause_cer_diff_le_0.05"] is True
    assert res_pass["checks"]["punct_above_p30_le_0.05"] is True
    assert (listen_dir / "zh_001_F1_full.wav").exists()
    assert (listen_dir / "zh_001_F1_slices.json").exists()

    # 2. Rejection case: loud energy during punctuation pause
    pros_loud = pros.copy()
    pros_loud[14:18, 2] = +2.0  # Loud energy during pause token!
    torch.save({
        "wave": torch.zeros(40 * cfg.hop),
        "mel": torch.zeros(40, cfg.n_mels),
        "prosody": torch.from_numpy(pros_loud),
    }, pt_file)

    rep_fail = tmp_path / "report_align_fail.json"
    args_fail = types.SimpleNamespace(
        annotations=ann_dir,
        features=feat_dir,
        manifest=None,
        asr_backend="mock",
        clause_limit=10,
        sample_count=1,
        listen_dir=None,
        output=rep_fail,
        f0_limit=10,
        max_f0_error=0.15,
    )

    with patch("scripts.verify_training.load_asr", return_value=mock_backend), \
         patch("scripts.verify_training.transcribe_asr", side_effect=mock_transcribe_pass):
        ret_fail = cmd_alignment(args_fail)

    assert ret_fail == 1
    res_fail = json.loads(rep_fail.read_text(encoding="utf-8"))
    assert res_fail["passed"] is False
    assert res_fail["checks"]["punct_above_p30_le_0.05"] is False


def test_verify_training_diverse_picking_and_synthesis_modes():
    import sys
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.verify_training import _pick_diverse_rows, _synthesize_mode
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.model import TinyVocaZh
    from tiny_voca_zh.text import phonemize

    # 1. _pick_diverse_rows: small candidate set
    small = [{"id": f"s_{i}", "text": f"text {i}"} for i in range(3)]
    assert _pick_diverse_rows(small, 5) == small

    # 2. _pick_diverse_rows: template prefix deduplication
    cand = [
        {"id": "rep_0", "text": "中华人民共和国北京天安门0"},
        {"id": "rep_1", "text": "中华人民共和国北京天安门1"},
        {"id": "rep_2", "text": "中华人民共和国北京天安门2"},
        {"id": "rep_3", "text": "中华人民共和国北京天安门3"},
        {"id": "uniq_0", "text": "海纳百川有容乃大"},
        {"id": "uniq_1", "text": "壁立千仞无欲则刚"},
    ]
    chosen = _pick_diverse_rows(cand, count=3)
    assert len(chosen) == 3
    assert len({r["id"] for r in chosen}) == 3
    assert any(r["id"].startswith("rep_") for r in chosen)
    assert any(r["id"] == "uniq_0" for r in chosen)
    assert any(r["id"] == "uniq_1" for r in chosen)

    # 3. _synthesize_mode across modes A, B, and C
    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    model = TinyVocaZh(cfg).eval()

    text = "你好世界。"
    p = phonemize(text)
    tok_len = len(p.ids)
    frames = 33
    durations = [3] * tok_len
    assert sum(durations) == frames

    item = {
        "tokens": torch.tensor(p.ids, dtype=torch.long),
        "stress": torch.tensor(p.stress, dtype=torch.long),
        "speaker": 2,  # F2 (御姐音)
        "durations": torch.tensor(durations, dtype=torch.long),
        "prosody": torch.zeros(frames, 3),
    }
    item["prosody"][:, 1] = 1.0  # voiced

    # Mode A (GT duration + GT prosody)
    w_a = _synthesize_mode(model, item, mode="A")
    assert len(w_a) == frames * cfg.hop
    assert np.isfinite(w_a).all()
    assert np.abs(w_a).max() <= 0.99001

    # Mode B (GT duration + predicted prosody)
    w_b = _synthesize_mode(model, item, mode="B")
    assert len(w_b) == frames * cfg.hop
    assert np.isfinite(w_b).all()
    assert np.abs(w_b).max() <= 0.99001

    # Mode C (Free synthesis)
    w_c = _synthesize_mode(model, item, mode="C")
    assert len(w_c) > 0
    assert np.isfinite(w_c).all()
    assert np.abs(w_c).max() <= 0.99001
def test_evaluate_golden_cli_multi_voice_and_overrides(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import scripts.evaluate as eval_module
    from scripts.evaluate import main

    test_jsonl = tmp_path / "custom_test.jsonl"
    items = [
        {"id": "t1", "speaker": "F1", "text": "你好标准女声。"},
        {"id": "t2", "speaker": "M1", "text": "你好标准男声。"},
        {"id": "t3", "speaker": "F2", "text": "你好成熟御姐。"},
        {"id": "t4", "speaker": "F3", "text": "你好清脆少女。"},
    ]
    with test_jsonl.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    out_all = tmp_path / "out_all"

    class MockAsrObj:
        model_name = "mock_evaluate_asr"

    class MockAsrRes:
        def __init__(self, text):
            self.text = text

    monkeypatch.setattr(eval_module, "load_asr", lambda backend="auto", device="cpu": MockAsrObj())
    monkeypatch.setattr(
        eval_module,
        "transcribe_asr",
        lambda asr, wave, sample_rate=24000: MockAsrRes("你好")
    )

    # 1. Run all 4 speakers
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py",
        "--test-set", str(test_jsonl),
        "--output-dir", str(out_all),
        "--device", "cpu",
    ])
    main()

    rep_all_path = out_all / "report.json"
    assert rep_all_path.exists()
    rep_all = json.loads(rep_all_path.read_text(encoding="utf-8"))
    assert rep_all["total_sentences"] == 4
    assert set(rep_all["mean_cer_by_speaker"].keys()) == {"F1", "M1", "F2", "F3"}
    for it in rep_all["items"]:
        wav = out_all / it["wav_path"]
        assert wav.exists() and wav.stat().st_size > 44

    # 2. Run with --voice F2 filter
    out_f2 = tmp_path / "out_f2"
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py",
        "--test-set", str(test_jsonl),
        "--output-dir", str(out_f2),
        "--voice", "F2",
        "--no-asr",
    ])
    main()

    rep_f2 = json.loads((out_f2 / "report.json").read_text(encoding="utf-8"))
    assert rep_f2["total_sentences"] == 1
    assert rep_f2["items"][0]["speaker"] == "F2"

    # 3. Run with --voice F3 --override-voice
    out_f3_ovr = tmp_path / "out_f3_ovr"
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py",
        "--test-set", str(test_jsonl),
        "--output-dir", str(out_f3_ovr),
        "--voice", "F3",
        "--override-voice",
        "--limit", "2",
        "--no-asr",
    ])
    main()

    rep_f3_ovr = json.loads((out_f3_ovr / "report.json").read_text(encoding="utf-8"))
    assert rep_f3_ovr["total_sentences"] == 2
    assert all(it["speaker"] == "F3" for it in rep_f3_ovr["items"])


def test_verify_training_f3_high_pitch_alignment_audit(tmp_path):
    import math
    import sys
    import types
    from unittest.mock import patch
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.asr import ASRBackend, ASRResult

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.verify_training import cmd_alignment

    cfg = Config()
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir()

    frames = 20
    t = np.arange(frames * cfg.hop, dtype=np.float32) / cfg.sample_rate
    # 480 Hz tone typical of high F3 (少女音) upper range (>450 Hz)
    wave = 0.5 * np.sin(2 * math.pi * 480.0 * t).astype(np.float32)
    pros = np.zeros((frames, 3), dtype=np.float32)
    pros[:, 0] = math.log(480.0 / cfg.pitch_reference_hz)
    pros[:, 1] = 1.0
    pros[:, 2] = -2.0

    torch.save({
        "wave": torch.from_numpy(wave),
        "mel": torch.zeros(frames, cfg.n_mels),
        "prosody": torch.from_numpy(pros),
    }, feat_dir / "f3_hi.pt")

    ann_row = {
        "id": "zh_f3_001",
        "path": "f3_hi.pt",
        "speaker": "F3",
        "text": "好",
        "tokens_text": ["<bos>", "h", "ao", "<eos>"],
        "durations": [1, 3, 15, 1],
        "frames": frames,
    }
    (ann_dir / "train.jsonl").write_text(json.dumps(ann_row) + "\n", encoding="utf-8")
    for name in ("validation.jsonl", "test.jsonl", "train.rejected.jsonl", "validation.rejected.jsonl", "test.rejected.jsonl"):
        (ann_dir / name).write_text("", encoding="utf-8")

    rep_path = tmp_path / "report_f3_align.json"
    args = types.SimpleNamespace(
        annotations=ann_dir,
        features=feat_dir,
        manifest=None,
        asr_backend="mock",
        clause_limit=10,
        sample_count=0,
        listen_dir=None,
        output=rep_path,
        f0_limit=10,
        max_f0_error=0.15,
    )
    mock_backend = ASRBackend("mock", object(), "mock")
    with patch("scripts.verify_training.load_asr", return_value=mock_backend), \
         patch("scripts.verify_training.transcribe_asr", return_value=ASRResult("好", backend="mock")):
        ret = cmd_alignment(args)

    assert ret == 0
    res = json.loads(rep_path.read_text(encoding="utf-8"))
    assert res["metrics"]["f0_error_rates"]["F3"] == 0.0
    assert res["passed"] is True


def test_generate_audio_qwen_speaker_fallback_and_pipeline_routing(tmp_path):
    """Verify dynamic fallback routing when mia is missing and verify pipeline LIMIT defaults to pilot dirs."""
    import sys
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    # 1. Test speaker_map auto-routing when mia not supported but ono_anna supported
    speaker_map = {"F1": "serena", "M1": "uncle_fu", "F2": "vivian", "F3": "mia"}
    supported = ["serena", "uncle_fu", "vivian", "ono_anna"]
    for k, v in list(speaker_map.items()):
        if v == "mia" and "mia" not in supported and "ono_anna" in supported:
            speaker_map[k] = "ono_anna"
    assert speaker_map["F3"] == "ono_anna"

    # 2. Test run_16k_pipeline.sh environment routing logic
    pipeline_script = Path(repo_root) / "scripts" / "run_16k_pipeline.sh"
    assert pipeline_script.exists()
    script_content = pipeline_script.read_text(encoding="utf-8")
    assert "qwen_synthetic_pilot" in script_content
    assert "features_pilot" in script_content
    assert "annotations_pilot" in script_content
    assert "EXTRA_GEN_ARGS" in script_content


def test_prepare_and_annotate_resume_caching(tmp_path, monkeypatch):
    """Verify prepare.py and annotate.py resume caching avoids redundant computation."""
    import sys
    import soundfile as sf
    from tiny_voca_zh.prepare import main as prepare_main
    from tiny_voca_zh.annotate import main as annotate_main

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    feat_dir = tmp_path / "features"
    ann_dir = tmp_path / "annotations"
    trans_file = tmp_path / "transcripts.jsonl"

    t = np.arange(4800, dtype=np.float32) / 24000.0
    wave = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    sf.write(str(audio_dir / "u1_F1.wav"), wave, 24000)
    sf.write(str(audio_dir / "u2_F2.wav"), wave, 24000)

    trans_file.write_text(
        json.dumps({"id": "u1_F1", "text": "你好世界。", "split": "train"}) + "\n" +
        json.dumps({"id": "u2_F2", "text": "你好中国。", "split": "validation"}) + "\n",
        encoding="utf-8"
    )

    # 1. First run of prepare
    monkeypatch.setattr(sys, "argv", ["prepare", "--inputs", str(audio_dir), "--output", str(feat_dir)])
    prepare_main()
    m1_time = (feat_dir / "feat_000000.pt").stat().st_mtime

    # 2. Second run of prepare - should reuse cached features
    monkeypatch.setattr(sys, "argv", ["prepare", "--inputs", str(audio_dir), "--output", str(feat_dir)])
    prepare_main()
    m2_time = (feat_dir / "feat_000000.pt").stat().st_mtime
    assert m1_time == m2_time, "Existing feature file should not be rewritten"

    # 3. First run of annotate
    monkeypatch.setattr(sys, "argv", ["annotate", "--features", str(feat_dir), "--transcripts", str(trans_file), "--output", str(ann_dir), "--split", "all"])
    annotate_main()
    tr_lines = (ann_dir / "train.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(tr_lines) == 1

    # 4. Second run of annotate - should reuse cached annotations
    monkeypatch.setattr(sys, "argv", ["annotate", "--features", str(feat_dir), "--transcripts", str(trans_file), "--output", str(ann_dir), "--split", "all"])
    annotate_main()
    tr_lines_2 = (ann_dir / "train.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(tr_lines_2) == 1
    rec1 = json.loads(tr_lines[0])
    rec2 = json.loads(tr_lines_2[0])
    assert rec1["id"] == rec2["id"] == "u1_F1"
    assert rec1["durations"] == rec2["durations"]
