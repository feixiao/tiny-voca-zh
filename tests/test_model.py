import torch
from tiny_voca_zh.config import Config
from tiny_voca_zh.model import TinyVocaZh, pulse_train, filtered, cepstrum_response
from tiny_voca_zh.text import phonemize


def test_model_parameters():
    cfg = Config()
    model = TinyVocaZh(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    # Should be approximately 4.54M parameters
    assert 4_400_000 < total_params < 4_700_000


def test_pulse_train():
    f0 = torch.tensor([[150.0, 160.0, 170.0, 180.0]])
    wave = pulse_train(f0, sample_rate=24000, hop=256)
    assert wave.shape == (1, 4 * 256)
    assert torch.isfinite(wave).all()


def test_vocoder_synthesis():
    cfg = Config()
    model = TinyVocaZh(cfg)
    frames = 6
    lengths = torch.tensor([frames])
    hidden = torch.randn(1, frames, cfg.channels)
    f0 = torch.full((1, frames), 200.0)
    wave = model.vocoder(hidden, f0, lengths)
    assert wave.shape == (1, frames * cfg.hop)
    assert torch.isfinite(wave).all()


def test_model_synthesize():
    cfg = Config()
    model = TinyVocaZh(cfg).eval()

    p = phonemize("你好，测试模型。")
    tokens = torch.tensor([p.ids])
    stress = torch.tensor([p.stress])
    lengths = torch.tensor([len(p)])
    speakers = torch.tensor([0])

    wave, wave_len, info = model.synthesize(tokens, stress, lengths, speakers)
    assert wave.ndim == 2
    assert wave.shape[0] == 1
    assert wave_len.item() > 0
    assert torch.isfinite(wave).all()
    assert "durations" in info
    assert "prosody" in info


def test_model_speed_and_pitch():
    from tiny_voca_zh.infer import DEFAULT_WEIGHTS, load_model
    if DEFAULT_WEIGHTS.exists():
        model = load_model(DEFAULT_WEIGHTS, "cpu")
    else:
        model = TinyVocaZh(Config()).eval()
        model.duration.out.bias.data[0] = 2.0

    p = phonemize("超快与超慢测试。")
    tokens = torch.tensor([p.ids])
    stress = torch.tensor([p.stress])
    lengths = torch.tensor([len(p)])
    speakers = torch.tensor([0])

    wave_fast, len_fast, _ = model.synthesize(tokens, stress, lengths, speakers, speed=1.5)
    wave_slow, len_slow, _ = model.synthesize(tokens, stress, lengths, speakers, speed=0.7)

    assert len_fast < len_slow
    assert torch.isfinite(wave_fast).all()
    assert torch.isfinite(wave_slow).all()
