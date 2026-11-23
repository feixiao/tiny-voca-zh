import json
from pathlib import Path
import torch
from tiny_voca_zh.config import Config
from tiny_voca_zh.data import continuous_pitch, BucketSampler, collate, AnnotatedDataset
from tiny_voca_zh.annotate import distribute_durations
from tiny_voca_zh.text import FINAL_IDS, PHONE_IDS


def test_continuous_pitch():
    pitch = torch.tensor([0.1, 0.2, 0.4, 0.0, 0.0, 0.8, 0.0])
    voiced = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    curve, trusted = continuous_pitch(pitch, voiced)
    assert curve.shape == pitch.shape
    assert trusted.shape == voiced.shape
    assert (curve >= 0.1).all()

def test_continuous_pitch_persona_interpolation_and_octave_filtering():
    import math
    ref = 220.0

    # 1. F2 profile: target ~185 Hz -> log(185/220) ~ -0.1733
    f2_log = math.log(185.0 / ref)
    pitch_f2 = torch.full((12,), f2_log)
    # Inject an octave doubling spike (+ln(2) ~ 0.693 > tolerance 0.45) at frame 5
    pitch_f2[5] = f2_log + 0.693
    voiced_f2 = torch.zeros(12)
    voiced_f2[2:9] = 1.0  # voiced core between frames 2 and 8

    curve_f2, trusted_f2 = continuous_pitch(pitch_f2, voiced_f2, tolerance=0.45)
    assert curve_f2.shape == (12,)
    assert trusted_f2[5] == 0.0, "Octave jump should be filtered from trusted set"
    assert abs(curve_f2[5].item() - f2_log) < 1e-4, "Spike at frame 5 should be interpolated smoothly"
    # Boundaries 0..1 and 9..11 should replicate the nearest valid pitch
    assert abs(curve_f2[0].item() - f2_log) < 1e-4
    assert abs(curve_f2[11].item() - f2_log) < 1e-4

    # 2. F3 profile: target ~285 Hz -> log(285/220) ~ +0.2589
    f3_log = math.log(285.0 / ref)
    pitch_f3 = torch.full((12,), f3_log)
    # Inject an octave halving drop (-ln(2) ~ -0.693 < -tolerance) at frame 6
    pitch_f3[6] = f3_log - 0.693
    voiced_f3 = torch.zeros(12)
    voiced_f3[3:8] = 1.0

    curve_f3, trusted_f3 = continuous_pitch(pitch_f3, voiced_f3, tolerance=0.45)
    assert trusted_f3[6] == 0.0, "Octave drop should be filtered from trusted set"
    assert abs(curve_f3[6].item() - f3_log) < 1e-4

    # 3. All unvoiced fallback to default
    curve_uv, trusted_uv = continuous_pitch(torch.zeros(8), torch.zeros(8), default=-0.173)
    assert (trusted_uv == 0.0).all()
    assert torch.allclose(curve_uv, torch.full((8,), -0.173))

def test_distribute_durations():
    sample_phone_id = next(iter(PHONE_IDS))
    tokens = [1, sample_phone_id, sample_phone_id, 2]  # bos, phone, phone, eos
    total_frames = 20
    durations = distribute_durations(tokens, total_frames)
    assert len(durations) == len(tokens)
    assert sum(durations) == total_frames
    assert durations[1] >= 1
    assert durations[2] >= 1

    # Empty tokens edge case
    assert distribute_durations([], 50) == []

    # Real dialogue phoneme sequences across all 4 personas
    from tiny_voca_zh.text import phonemize
    dialogues = {
        "F1": "你好，欢迎使用汉语超轻量级语音合成系统。",
        "M1": "早上好，今天的跨国视频会议准备得怎么样了？",
        "F2": "职场如战场，决策需要理智与远见。无论面对多大压力，保持沉稳才是取胜之道。",
        "F3": "今天天气真好呀，阳光明媚，微风轻拂，我们一起去公园散步吧！",
    }
    for voice, text in dialogues.items():
        p = phonemize(text)
        toks = list(p.ids)
        n = len(toks)
        for tf in (n, n + 1, n * 2 + 3, n * 5 + 7, 300):
            durs = distribute_durations(toks, tf)
            assert len(durs) == n, f"Length mismatch for {voice}"
            assert sum(durs) == tf, f"Frame conservation failure for {voice}"
            assert all(d >= 1 for d in durs), f"Duration floor violation for {voice}"
            assert max(durs) - min(durs) <= 1, f"Uniformity violation for {voice}"


def test_bucket_sampler():
    lengths = [10, 15, 20, 25, 30, 35, 40, 45, 50]
    sampler = BucketSampler(lengths, frame_budget=60, max_batch=4, seed=42)
    batch = sampler.next()
    assert len(batch) <= 4
    # Check reproducibility
    state = sampler.state()
    b2 = sampler.next()
    sampler.load_state(state)
    b3 = sampler.next()
    assert b2 == b3

def test_bucket_sampler_speaker_balancing():
    # 90 items of F1 and 10 items of F2 (9:1 imbalance)
    speakers = ["F1"] * 90 + ["F2"] * 10
    lengths = [20] * 100
    sampler = BucketSampler(lengths, frame_budget=100, max_batch=10, seed=42, pool=200, speakers=speakers)
    assert sampler.sampling_weights is not None

    sampled_spks = []
    for _ in range(20):
        batch = sampler.next()
        for idx in batch:
            sampled_spks.append(speakers[idx])

    f1_count = sampled_spks.count("F1")
    f2_count = sampled_spks.count("F2")
    # Balanced sampling should bring 9:1 imbalance close to 1:1 (~40% - 60% F2)
    f2_ratio = f2_count / (f1_count + f2_count)
    assert 0.35 <= f2_ratio <= 0.65, f"Expected balanced F2 ratio ~0.50, got {f2_ratio:.2%}"

    # Check reproducibility with state saving
    state = sampler.state()
    b_next = sampler.next()
    sampler.load_state(state)
    b_restored = sampler.next()
    assert b_next == b_restored

def test_bucket_sampler_four_speaker_balancing():
    # 4 speakers with heavy imbalance: F1=70, M1=10, F2=10, F3=10 and heterogeneous lengths
    torch.manual_seed(123)
    speakers = ["F1"] * 70 + ["M1"] * 10 + ["F2"] * 10 + ["F3"] * 10
    lengths = torch.randint(10, 50, (100,)).tolist()
    frame_budget = 120
    max_batch = 8
    sampler = BucketSampler(lengths, frame_budget=frame_budget, max_batch=max_batch, seed=42, pool=256, speakers=speakers)

    sampled_counts = {"F1": 0, "M1": 0, "F2": 0, "F3": 0}
    for _ in range(50):
        batch = sampler.next()
        assert len(batch) <= max_batch, f"Batch size {len(batch)} exceeded max_batch {max_batch}"
        max_len = max(lengths[i] for i in batch)
        if len(batch) > 1:
            assert len(batch) * max_len <= frame_budget, f"Frame budget exceeded: {len(batch)} * {max_len} > {frame_budget}"
        for idx in batch:
            sampled_counts[speakers[idx]] += 1

    total = sum(sampled_counts.values())
    proportions = {k: v / total for k, v in sampled_counts.items()}
    for spk, p in proportions.items():
        assert 0.15 <= p <= 0.35, f"Speaker {spk} proportion {p:.2%} outside expected ~25% balance range!"

    # State serialization and determinism with multi-speaker sampler
    saved_state = sampler.state()
    b_next1 = sampler.next()
    b_next2 = sampler.next()

    sampler.load_state(saved_state)
    b_restored1 = sampler.next()
    b_restored2 = sampler.next()

    assert b_next1 == b_restored1
    assert b_next2 == b_restored2

def test_collate_function():
    item1 = {
        "tokens": torch.tensor([1, 10, 2]),
        "tones": torch.tensor([0, 1, 0]),
        "durations": torch.tensor([1, 4, 1]),
        "speaker": 0,
        "wave": torch.randn(6 * 256),
        "mel": torch.randn(6, 80),
        "prosody": torch.randn(6, 3),
        "pitch_trusted": torch.ones(6),
    }
    item2 = {
        "tokens": torch.tensor([1, 12, 14, 2]),
        "tones": torch.tensor([0, 2, 3, 0]),
        "durations": torch.tensor([1, 3, 3, 1]),
        "speaker": 1,
        "wave": torch.randn(8 * 256),
        "mel": torch.randn(8, 80),
        "prosody": torch.randn(8, 3),
        "pitch_trusted": torch.ones(8),
    }
    item3 = {
        "tokens": torch.tensor([1, 15, 2]),
        "tones": torch.tensor([0, 4, 0]),
        "durations": torch.tensor([1, 5, 1]),
        "speaker": 2,
        "wave": torch.randn(7 * 256),
        "mel": torch.randn(7, 80),
        "prosody": torch.randn(7, 3),
        "pitch_trusted": torch.ones(7),
    }
    item4 = {
        "tokens": torch.tensor([1, 16, 17, 18, 2]),
        "tones": torch.tensor([0, 1, 2, 3, 0]),
        "durations": torch.tensor([1, 2, 2, 2, 1]),
        "speaker": 3,
        "wave": torch.randn(8 * 256),
        "mel": torch.randn(8, 80),
        "prosody": torch.randn(8, 3),
        "pitch_trusted": torch.ones(8),
    }

    batch = collate([item1, item2, item3, item4])
    assert batch["tokens"].shape == (4, 5)
    assert batch["tones"].shape == (4, 5)
    assert batch["token_lengths"].tolist() == [3, 4, 3, 5]
    assert batch["frame_lengths"].tolist() == [6, 8, 7, 8]
    assert batch["speakers"].tolist() == [0, 1, 2, 3]
    assert batch["stress"].shape == (4, 5)
    assert batch["wave"].shape == (4, 8 * 256)
    assert batch["mel"].shape == (4, 8, 80)
    assert batch["prosody"].shape == (4, 8, 3)
    assert batch["pitch_trusted"].shape == (4, 8)
    assert batch["durations"].shape == (4, 5)

    # Padding invariants: padded tokens and frames are strictly zero
    assert batch["tokens"][0, 3:].tolist() == [0, 0]
    assert batch["durations"][0, 3:].tolist() == [0, 0]
    assert batch["mel"][0, 6:].abs().sum().item() == 0.0
    assert batch["pitch_trusted"][0, 6:].tolist() == [0.0, 0.0]
    assert batch["wave"][0, 6 * 256:].abs().sum().item() == 0.0


def test_collate_with_extreme_padding_and_stress_tones_fallbacks():
    from tiny_voca_zh.train import TrainingSystem

    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    system = TrainingSystem(cfg).train()

    # 1. Short utterance (F2, 3 tokens, 4 frames) with only stress provided
    short_item = {
        "tokens": torch.tensor([1, 10, 2], dtype=torch.long),
        "stress": torch.tensor([0, 2, 0], dtype=torch.long),
        "durations": torch.tensor([1, 2, 1], dtype=torch.long),
        "speaker": 2,  # F2
        "wave": torch.randn(4 * cfg.hop),
        "mel": torch.randn(4, cfg.n_mels),
        "prosody": torch.zeros(4, 3),
        "pitch_trusted": torch.ones(4),
    }
    short_item["prosody"][:, 1] = 1.0

    # 2. Long utterance (F3, 20 tokens, 60 frames) with only tones provided
    long_toks = [1] + [15] * 18 + [2]
    long_durs = [2] + [3] * 18 + [4]
    long_item = {
        "tokens": torch.tensor(long_toks, dtype=torch.long),
        "tones": torch.zeros(20, dtype=torch.long),
        "durations": torch.tensor(long_durs, dtype=torch.long),
        "speaker": 3,  # F3
        "wave": torch.randn(60 * cfg.hop),
        "mel": torch.randn(60, cfg.n_mels),
        "prosody": torch.zeros(60, 3),
        "pitch_trusted": torch.ones(60),
    }
    long_item["prosody"][:, 1] = 1.0

    batch = collate([short_item, long_item])

    # Shape invariants
    assert batch["tokens"].shape == (2, 20)
    assert batch["stress"].shape == (2, 20)
    assert batch["tones"].shape == (2, 20)
    assert batch["durations"].shape == (2, 20)
    assert batch["mel"].shape == (2, 60, cfg.n_mels)
    assert batch["prosody"].shape == (2, 60, 3)
    assert batch["pitch_trusted"].shape == (2, 60)
    assert batch["wave"].shape == (2, 60 * cfg.hop)
    assert batch["speakers"].tolist() == [2, 3]
    assert batch["token_lengths"].tolist() == [3, 20]
    assert batch["frame_lengths"].tolist() == [4, 60]

    # Fallback invariants: stress -> tones for short_item; tones -> stress for long_item
    assert batch["tones"][0, :3].tolist() == [0, 2, 0]
    assert batch["stress"][1, :].sum().item() == 0

    # Zero-padding invariants across the 15x disparity boundary
    assert batch["tokens"][0, 3:].abs().sum().item() == 0
    assert batch["durations"][0, 3:].abs().sum().item() == 0
    assert batch["mel"][0, 4:].abs().sum().item() == 0.0
    assert batch["prosody"][0, 4:].abs().sum().item() == 0.0
    assert batch["pitch_trusted"][0, 4:].abs().sum().item() == 0.0
    assert batch["wave"][0, 4 * cfg.hop:].abs().sum().item() == 0.0

    # Loss execution through full training system objective
    loss, terms, _ = system.objective(batch, teacher_probability=0.5)
    assert torch.isfinite(loss).item() and loss.item() > 0.0
    for term_name in ("duration", "pause", "pitch", "voicing", "energy", "mel_head", "stft", "mel"):
        assert term_name in terms
        val = terms[term_name]
        assert torch.isfinite(val).item() and val.item() >= 0.0


def test_annotated_dataset_multi_speaker(tmp_path):
    feat_dir = tmp_path / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    speakers = ["F1", "M1", "F2", "F3"]
    rows = []
    for idx, spk in enumerate(speakers):
        feat_file = feat_dir / f"utt_{idx}.pt"
        frames = 10
        torch.save({
            "wave": torch.randn(frames * 256),
            "mel": torch.randn(frames, 80),
            "prosody": torch.stack([
                torch.full((frames,), 0.2),
                torch.ones(frames),
                torch.zeros(frames),
            ], dim=-1),
        }, feat_file)

        rows.append({
            "path": f"features/utt_{idx}.pt",
            "tokens": [1, 10, 2],
            "tones": [0, 1, 0],
            "durations": [2, 6, 2],
            "frames": frames,
            "speaker": spk,
        })

    manifest_path = tmp_path / "train.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Test with custom 4-speaker configuration (F1, M1, F2, F3)
    cfg_custom = Config(speakers=("F1", "M1", "F2", "F3"))
    dataset_custom = AnnotatedDataset(manifest_path, cfg_custom, acoustic_root=tmp_path)
    assert len(dataset_custom) == 4

    for idx in range(4):
        item = dataset_custom[idx]
        assert item["speaker"] == idx
        assert item["tokens"].tolist() == [1, 10, 2]
        assert item["durations"].tolist() == [2, 6, 2]
        assert torch.isfinite(item["wave"]).all()
        assert torch.isfinite(item["mel"]).all()
        assert torch.isfinite(item["prosody"]).all()

    # Test with default Config where speakers are (F1, M1, F2, M2)
    # F3 is not in default speakers tuple, so it safely falls back to slot 0 (F1)
    cfg_default = Config()
    dataset_default = AnnotatedDataset(manifest_path, cfg_default, acoustic_root=tmp_path)
    assert dataset_default[0]["speaker"] == 0  # F1
    assert dataset_default[1]["speaker"] == 1  # M1
    assert dataset_default[2]["speaker"] == 2  # F2
    assert dataset_default[3]["speaker"] == 0  # F3 fallback to slot 0

    # Alias normalization in AnnotatedDataset (御姐 -> F2, 少女 -> F3)
    alias_manifest = tmp_path / "train_alias.jsonl"
    alias_rows = [dict(rows[0], speaker="御姐"), dict(rows[1], speaker="少女")]
    alias_manifest.write_text("\n".join(json.dumps(r) for r in alias_rows) + "\n", encoding="utf-8")
    dataset_alias = AnnotatedDataset(alias_manifest, cfg_custom, acoustic_root=tmp_path)
    assert dataset_alias.speakers == ["F2", "F3"]
    assert dataset_alias[0]["speaker"] == 2
    assert dataset_alias[1]["speaker"] == 3
def test_journal_and_atomic_file_operations(tmp_path):
    import hashlib
    import pytest
    from tiny_voca_zh.journal import (
        file_hash, json_safe, recover, append as j_append, atomic_json as j_atomic_json
    )
    from tiny_voca_zh.data import append as d_append, atomic_json as d_atomic_json

    # 1. json_safe serialization with primitive, float, binary, memoryview, dict, and list
    assert json_safe(123) == 123
    assert json_safe("tiny-voca") == "tiny-voca"
    assert json_safe(True) is True
    assert json_safe(None) is None
    assert json_safe(float("inf")) == "inf"
    assert json_safe(float("nan")) == "nan"
    assert json_safe(b"tiny-voca")["binary_bytes"] == 9
    assert json_safe(bytearray(b"bytearray_test"))["binary_bytes"] == 14
    mv = memoryview(b"acoustic_features")
    assert json_safe(mv)["binary_bytes"] == 17
    assert json_safe({"spk": ["F1", "M1", "F2", "F3"]}) == {"spk": ["F1", "M1", "F2", "F3"]}

    with pytest.raises(TypeError, match="unsupported provenance type"):
        json_safe(object())

    # 2. file_hash
    test_file = tmp_path / "hash_test.bin"
    test_file.write_bytes(b"tiny-voca-zh-acoustic-manifest")
    assert file_hash(test_file) == hashlib.sha256(b"tiny-voca-zh-acoustic-manifest").hexdigest()

    # 3. Crash-recovery on non-existent, empty, and truncated JSONL tails
    assert recover(tmp_path / "non_existent.jsonl") == []

    empty_journal = tmp_path / "empty.jsonl"
    empty_journal.touch()
    assert recover(empty_journal) == []

    journal_path = tmp_path / "journal.jsonl"
    with journal_path.open("a", encoding="utf-8") as f:
        j_append(f, {"step": 1, "loss": 0.42})
        j_append(f, {"step": 2, "loss": 0.35})
        with pytest.raises(ValueError):
            j_append(f, {"val": float("nan")})

    # Simulate an abrupt crash writing half a record without trailing LF
    with journal_path.open("ab") as f:
        f.write(b'{"step": 3, "loss": ')

    records = recover(journal_path)
    assert len(records) == 2
    assert records[0]["step"] == 1
    assert records[1]["step"] == 2

    # Truncated record was safely excised from disk
    with journal_path.open("r", encoding="utf-8") as f:
        cleaned_lines = [line.strip() for line in f if line.strip()]
        assert len(cleaned_lines) == 2

    # 4. Atomic JSON persistence in data.py and journal.py with overwrite
    data_meta = tmp_path / "data_meta.json"
    journal_meta = tmp_path / "journal_meta.json"
    d_atomic_json(data_meta, {"status": "init", "voices": 2})
    j_atomic_json(journal_meta, {"status": "init", "voices": 2})
    # Atomic overwrite
    d_atomic_json(data_meta, {"status": "ok", "voices": 4})
    j_atomic_json(journal_meta, {"status": "ok", "voices": 4})
    assert json.loads(data_meta.read_text(encoding="utf-8")) == {"status": "ok", "voices": 4}
    assert json.loads(journal_meta.read_text(encoding="utf-8")) == {"status": "ok", "voices": 4}
def test_annotated_dataset_options_and_metadata(tmp_path):
    from tiny_voca_zh.text import FINAL_IDS

    feat_dir = tmp_path / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    sample_final_id = next(iter(FINAL_IDS))
    frames = 8
    feat_file = feat_dir / "sample.pt"
    torch.save({
        "wave": torch.zeros(frames * 256),
        "mel": torch.zeros(frames, 80),
        "prosody": torch.zeros(frames, 3),  # voiced channel 0.0
    }, feat_file)

    manifest_path = tmp_path / "dataset.jsonl"
    manifest_path.write_text(json.dumps({
        "path": "features/sample.pt",
        "tokens": [1, sample_final_id, 2],
        "durations": [2, 4, 2],
        "stress": [-5, 2, 99],
        "frames": frames,
        "speaker": "F2",
    }) + "\n", encoding="utf-8")

    cfg = Config()

    # 1. voiced_vowels=True enforces voicing on vowel frames
    ds_voiced = AnnotatedDataset(manifest_path, cfg, acoustic_root=tmp_path, voiced_vowels=True, cache=True)
    item_v = ds_voiced[0]
    assert item_v["prosody"][:2, 1].sum() == 0.0
    assert (item_v["prosody"][2:6, 1] == 1.0).all()
    assert item_v["prosody"][6:, 1].sum() == 0.0

    # 2. voiced_vowels=False preserves original unvoiced flags
    ds_unvoiced = AnnotatedDataset(manifest_path, cfg, acoustic_root=tmp_path, voiced_vowels=False, cache=False)
    item_unv = ds_unvoiced[0]
    assert (item_unv["prosody"][:, 1] == 0.0).all()

    # 3. Stress clamping within [0, cfg.num_stress - 1]
    assert item_v["stress"].tolist() == [0, 2, cfg.num_stress - 1]

    # 4. Cache identity: cache=True reuses python object; cache=False instantiates fresh
    assert ds_voiced[0] is ds_voiced[0]
    assert ds_unvoiced[0] is not ds_unvoiced[0]

    # 5. Metadata annotations.json resolution
    sub_dir = tmp_path / "sub_data"
    sub_dir.mkdir()
    sub_manifest = sub_dir / "train.jsonl"
    sub_manifest.write_text(json.dumps({
        "path": "sample.pt",
        "tokens": [1],
        "durations": [2],
        "frames": 2,
    }) + "\n", encoding="utf-8")
    meta_path = sub_dir / "annotations.json"
    meta_path.write_text(json.dumps({
        "acoustic_root": str(feat_dir),
        "fingerprint": "meta_fp_test_123",
    }), encoding="utf-8")

    ds_meta = AnnotatedDataset(sub_manifest, cfg)
    assert ds_meta.root == feat_dir
    assert ds_meta.annotation == "meta_fp_test_123"

    # 6. Empty manifest raises ValueError
    empty_manifest = tmp_path / "empty.jsonl"
    empty_manifest.write_text("", encoding="utf-8")
    try:
        AnnotatedDataset(empty_manifest, cfg)
        assert False, "Empty manifest should raise ValueError"
    except ValueError as exc:
        assert "empty dataset manifest" in str(exc)
def test_continuous_pitch_boundary_cases_and_outlier_filtering():
    # 1. Exactly 1 voiced frame: flat broadcast across all frames
    p1 = torch.tensor([0.0, 0.0, 0.75, 0.0, 0.0])
    v1 = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0])
    c1, t1 = continuous_pitch(p1, v1, default=0.0)
    assert torch.allclose(c1, torch.full((5,), 0.75))
    assert torch.equal(t1, v1)

    # 2. Exactly 2 voiced frames: linear interpolation between, flat extrapolation outside
    p2 = torch.tensor([0.0, 0.2, 0.0, 0.6, 0.0])
    v2 = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0])
    c2, t2 = continuous_pitch(p2, v2, default=0.0)
    assert torch.allclose(c2, torch.tensor([0.2, 0.2, 0.4, 0.6, 0.6]))
    assert torch.equal(t2, v2)

    # 3. Outlier spike rejection via local median filter
    p3 = torch.tensor([0.2, 0.21, 5.0, 0.22, 0.23])
    v3 = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])
    c3, t3 = continuous_pitch(p3, v3, tolerance=0.45)
    assert t3[2].item() == 0.0, "Spike at index 2 must be marked untrusted"
    assert abs(c3[2].item() - 0.215) < 0.01, "Outlier must be smoothly bridged"

    # 4. BucketSampler single speaker sets sampling_weights to None (uniform mode)
    lengths = [10, 20, 30, 40, 50]
    bs = BucketSampler(lengths, frame_budget=60, max_batch=4, seed=42, pool=16, speakers=["F1"] * 5)
    assert bs.sampling_weights is None
    batch = bs.next()
    assert len(batch) <= 4
    assert len(batch) * max(lengths[i] for i in batch) <= 60


def test_annotated_dataset_caching_voicing_and_stress_clamping(tmp_path):
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()

    final_tok = next(iter(FINAL_IDS))
    non_final_tok = 1  # consonant / punctuation
    torch.save({
        "mel": torch.randn(4, 80),
        "wave": torch.randn(4 * 256),
        "prosody": torch.tensor([
            [0.1, 0.0, 50.0],
            [0.2, 0.0, 52.0],
            [0.3, 0.0, 55.0],
            [0.4, 0.0, 56.0],
        ])
    }, feat_dir / "utt_test.pt")

    manifest = tmp_path / "manifest_test.jsonl"
    manifest.write_text(json.dumps({
        "path": "features/utt_test.pt",
        "tokens": [non_final_tok, final_tok],
        "durations": [2, 2],
        "frames": 4,
        "speaker": "F1",
        "stress": [-5, 999],  # out of bounds values
    }) + "\n", encoding="utf-8")

    cfg = Config()

    # 1. voiced_vowels=False preserves pure acoustic unvoiced frames
    ds_no_vowel = AnnotatedDataset(manifest, cfg, acoustic_root=tmp_path, cache=False, voiced_vowels=False)
    item_no = ds_no_vowel[0]
    assert (item_no["prosody"][:, 1] == 0.0).all()
    assert ds_no_vowel._cache is None

    # 2. voiced_vowels=True boosts vowel phoneme frames to 1.0
    ds_with_vowel = AnnotatedDataset(manifest, cfg, acoustic_root=tmp_path, cache=True, voiced_vowels=True)
    item_yes = ds_with_vowel[0]
    assert (item_yes["prosody"][:2, 1] == 0.0).all()
    assert (item_yes["prosody"][2:, 1] == 1.0).all()

    # 3. Object caching identity
    assert ds_with_vowel._cache is not None and 0 in ds_with_vowel._cache
    assert ds_with_vowel[0] is item_yes

    # 4. Stress values clamped strictly to [0, cfg.num_stress - 1]
    assert item_yes["stress"][0].item() == 0
    assert item_yes["stress"][1].item() == cfg.num_stress - 1


def test_collate_four_personas_heterogeneous_padding():
    from tiny_voca_zh.data import collate

    cfg = Config(speakers=("F1", "M1", "F2", "F3"))

    # Heterogeneous lengths across all 4 personas: F1 (idx 0), M1 (idx 1), F2 (idx 2), F3 (idx 3)
    items = []
    speaker_indices = [0, 1, 2, 3]
    token_lens = [5, 7, 4, 9]
    frame_lens = [10, 16, 8, 20]

    for s_idx, t_len, f_len in zip(speaker_indices, token_lens, frame_lens):
        items.append({
            "tokens": torch.arange(1, t_len + 1, dtype=torch.long),
            "stress": torch.full((t_len,), s_idx, dtype=torch.long),
            "durations": torch.full((t_len,), f_len // t_len + 1, dtype=torch.long),
            "speaker": s_idx,
            "wave": torch.ones(f_len * cfg.hop),
            "mel": torch.ones(f_len, cfg.n_mels),
            "prosody": torch.ones(f_len, 3),
            "pitch_trusted": torch.ones(f_len),
        })

    batch = collate(items)

    # 1. Batch dimension & length invariants
    assert batch["tokens"].shape == (4, 9)
    assert batch["speakers"].tolist() == [0, 1, 2, 3]
    assert batch["token_lengths"].tolist() == [5, 7, 4, 9]
    assert batch["frame_lengths"].tolist() == [10, 16, 8, 20]

    # 2. Strict right-zero-padding on shortest item (idx 2, F2, t_len=4, f_len=8)
    assert (batch["tokens"][2, 4:] == 0).all()
    assert (batch["stress"][2, 4:] == 0).all()
    assert (batch["durations"][2, 4:] == 0).all()
    assert (batch["mel"][2, 8:] == 0).all()
    assert (batch["wave"][2, 8 * cfg.hop:] == 0).all()
    assert (batch["prosody"][2, 8:] == 0).all()
    assert (batch["pitch_trusted"][2, 8:] == 0).all()

    # 3. Valid unpadded frame integrity on shortest item
    assert (batch["mel"][2, :8] == 1.0).all()
    assert (batch["wave"][2, :8 * cfg.hop] == 1.0).all()
    assert (batch["tokens"][2, :4] == torch.tensor([1, 2, 3, 4])).all()


def test_annotated_dataset_resilience_and_budget_bounds(tmp_path):
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.data import AnnotatedDataset, BucketSampler
    import pytest

    cfg = Config()
    feat_dir = tmp_path / "features"
    feat_dir.mkdir(parents=True)

    # 1. Create a valid dummy feature file
    feat_file = feat_dir / "valid.pt"
    torch.save({
        "wave": torch.zeros(10 * cfg.hop),
        "mel": torch.zeros(10, cfg.n_mels),
        "prosody": torch.zeros(10, 3),
    }, feat_file)

    # 2. Manifest with interspersed empty/whitespace lines and missing speaker field
    manifest_path = tmp_path / "train.jsonl"
    manifest_content = (
        "\n\n"
        + json.dumps({
            "path": "features/valid.pt",
            "tokens": [1, 2, 3],
            "durations": [3, 3, 4],
            "frames": 10,
        })
        + "\n   \n"
        + json.dumps({
            "path": "features/missing.pt",
            "tokens": [4, 5],
            "durations": [5, 5],
            "frames": 10,
            "speaker": "F2",
        })
        + "\n\n"
    )
    manifest_path.write_text(manifest_content, encoding="utf-8")

    ds = AnnotatedDataset(manifest_path, cfg, acoustic_root=tmp_path)
    assert len(ds) == 2
    # Item 0 has no speaker field -> defaults to F1 (speaker_idx 0)
    assert ds.speakers[0] == "F1"
    item0 = ds[0]
    assert item0["speaker"] == 0
    assert item0["tokens"].tolist() == [1, 2, 3]

    # Item 1 references non-existent feature file -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        _ = ds[1]

    # 3. BucketSampler oversized utterance handling (exceeding frame_budget)
    oversized_lengths = [500, 600, 700]
    sampler = BucketSampler(oversized_lengths, frame_budget=100, max_batch=4, seed=42, pool=12)
    for _ in range(6):
        batch = sampler.next()
        assert len(batch) == 1
        assert batch[0] in [0, 1, 2]

    # 4. BucketSampler single-speaker vs multi-speaker sampling weights
    single_spk_sampler = BucketSampler([10, 20, 30], frame_budget=100, max_batch=4, seed=42, speakers=["F1", "F1", "F1"])
    assert single_spk_sampler.sampling_weights is None

    multi_spk_sampler = BucketSampler([10, 20, 30], frame_budget=100, max_batch=4, seed=42, speakers=["F1", "F1", "F2"])
    assert multi_spk_sampler.sampling_weights is not None
    assert torch.isclose(multi_spk_sampler.sampling_weights.sum(), torch.tensor(1.0))
