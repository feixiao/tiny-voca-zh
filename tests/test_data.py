import json
from pathlib import Path
import torch
from tiny_voca_zh.config import Config
from tiny_voca_zh.data import continuous_pitch, BucketSampler, collate, AnnotatedDataset
from tiny_voca_zh.annotate import distribute_durations
from tiny_voca_zh.text import PHONE_IDS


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
    # 4 speakers with heavy imbalance: F1=70, M1=10, F2=10, F3=10
    speakers = ["F1"] * 70 + ["M1"] * 10 + ["F2"] * 10 + ["F3"] * 10
    lengths = [20] * 100
    sampler = BucketSampler(lengths, frame_budget=100, max_batch=10, seed=42, pool=200, speakers=speakers)

    sampled_counts = {"F1": 0, "M1": 0, "F2": 0, "F3": 0}
    for _ in range(40):
        batch = sampler.next()
        for idx in batch:
            sampled_counts[speakers[idx]] += 1

    total = sum(sampled_counts.values())
    proportions = {k: v / total for k, v in sampled_counts.items()}
    for spk, p in proportions.items():
        assert 0.15 <= p <= 0.35, f"Speaker {spk} proportion {p:.2%} outside expected ~25% balance range!"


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
