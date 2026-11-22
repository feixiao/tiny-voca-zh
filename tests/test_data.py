import torch
from tiny_voca_zh.data import continuous_pitch, BucketSampler, collate
from tiny_voca_zh.annotate import distribute_durations
from tiny_voca_zh.text import PHONE_IDS


def test_continuous_pitch():
    pitch = torch.tensor([0.1, 0.2, 0.4, 0.0, 0.0, 0.8, 0.0])
    voiced = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    curve, trusted = continuous_pitch(pitch, voiced)
    assert curve.shape == pitch.shape
    assert trusted.shape == voiced.shape
    assert (curve >= 0.1).all()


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

    batch = collate([item1, item2, item3])
    assert batch["tokens"].shape == (3, 4)
    assert batch["tones"].shape == (3, 4)
    assert batch["token_lengths"].tolist() == [3, 4, 3]
    assert batch["frame_lengths"].tolist() == [6, 8, 7]
    assert batch["speakers"].tolist() == [0, 1, 2]
