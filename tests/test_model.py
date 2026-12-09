import pytest
import torch
import torch.nn.functional as F
from tiny_voca_zh.config import Config
from tiny_voca_zh.model import TinyVocaZh, pulse_train, filtered, cepstrum_response, smooth_voiced_gate
from tiny_voca_zh.text import SYMBOL_TO_ID, phonemize
from tiny_voca_zh.warm_start import LEGACY_IPA_SOURCES, apply_legacy_warm_start, set_vocoder_trainable
from tiny_voca_zh.train import TrainingSystem


def test_model_parameters():
    cfg = Config()
    model = TinyVocaZh(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    # Total parameter scale: 4.54M parameters
    assert 4_530_000 < total_params < 4_550_000

    # Lightweight physical Source-Filter vocoder: ~25.8k parameters
    vocoder_params = sum(p.numel() for p in model.vocoder.parameters())
    assert 25_000 < vocoder_params < 27_000
    assert vocoder_params == 25_862

    # 4-speaker model (F1, M1, F2, F3) parameter preservation
    model_4spk = TinyVocaZh(Config(speakers=("F1", "M1", "F2", "F3")))
    assert sum(p.numel() for p in model_4spk.parameters()) == total_params
def test_config_invariants_and_serialization():
    from dataclasses import FrozenInstanceError
    from tiny_voca_zh.config import CHECKPOINT_FORMAT, ANNOTATION_VERSION

    assert CHECKPOINT_FORMAT == 4
    assert ANNOTATION_VERSION == 3

    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    with pytest.raises((FrozenInstanceError, AttributeError)):
        cfg.sample_rate = 16000

    d = cfg.to_dict()
    assert isinstance(d["speakers"], list)
    assert d["speakers"] == ["F1", "M1", "F2", "F3"]
    assert d["sample_rate"] == 24000

    d["obsolete_historical_field"] = "should_be_ignored"
    cfg_loaded = Config.from_dict(d)
    assert cfg_loaded == cfg
    assert isinstance(cfg_loaded.speakers, tuple)
    assert not hasattr(cfg_loaded, "obsolete_historical_field")

    fp = cfg.acoustic_fingerprint
    assert isinstance(fp, str) and len(fp) == 64
    assert fp == cfg.acoustic_fingerprint


def test_pulse_train():
    f0 = torch.tensor([[150.0, 160.0, 170.0, 180.0]])
    # 1. Schroeder phase pulse train
    wave = pulse_train(f0, sample_rate=24000, hop=256, limit=0.22, schroeder=True)
    assert wave.shape == (1, 4 * 256)
    assert torch.isfinite(wave).all()
    rms = wave.pow(2).mean().sqrt()
    crest = wave.abs().max() / rms
    assert crest < 4.0  # Schroeder phase eliminates Dirac spike (crest ~3 vs old ~12)
    assert 0.8 < wave.pow(2).mean() < 1.2  # Unit power

    # 2. Dirac spike fallback
    wave_dirac = pulse_train(f0, sample_rate=24000, hop=256, limit=0.47, schroeder=False)
    assert wave_dirac.shape == (1, 4 * 256)
    assert torch.isfinite(wave_dirac).all()

    # 3. Target F0 pulse trains across all 4 personas (F1, M1, F2, F3)
    persona_f0s = [
        ("F1", 245.0),
        ("M1", 180.0),
        ("F2", 185.0),
        ("F3", 285.0),
    ]
    for spk, target_hz in persona_f0s:
        f0_spk = torch.full((1, 8), target_hz)
        wave_spk = pulse_train(f0_spk, sample_rate=24000, hop=256, limit=0.22, schroeder=True)
        assert wave_spk.shape == (1, 8 * 256) and torch.isfinite(wave_spk).all(), f"Failed finite wave for {spk}"
        rms_spk = wave_spk.pow(2).mean().sqrt()
        assert 0.8 < rms_spk.item() < 1.2, f"Failed unit RMS for {spk} ({rms_spk.item():.3f})"
        crest_spk = wave_spk.abs().max() / rms_spk
        assert crest_spk < 4.0, f"Crest factor {crest_spk.item():.2f} exceeds 4.0 for {spk}"

def test_smooth_voiced_gate():
    voiced = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
    hop = 256
    gate = smooth_voiced_gate(voiced, hop)
    assert gate.shape == (1, 4 * hop)
    assert torch.isfinite(gate).all()
    assert (gate >= 0.0).all() and (gate <= 1.0).all()
    # Unvoiced start should be near 0, voiced center should be 1
    assert gate[0, 0] == 0.0
    assert gate[0, 2 * hop] == 1.0
    diffs = gate[0, 1:] - gate[0, :-1]
    assert diffs.abs().max().item() <= (1.0 / hop) + 1e-6

    # Batched multi-speaker voicing patterns
    voiced_batch = torch.tensor([
        [0.0, 1.0, 1.0, 0.0],  # F1: centered voicing
        [1.0, 1.0, 1.0, 1.0],  # M1: continuous voiced
        [0.0, 0.0, 0.0, 0.0],  # F2: unvoiced/silent
        [0.0, 0.5, 1.0, 0.5],  # F3: smooth crescendo/decrescendo
    ])
    gate_batch = smooth_voiced_gate(voiced_batch, hop)
    assert gate_batch.shape == (4, 4 * hop)
    assert torch.isfinite(gate_batch).all()
    assert (gate_batch >= 0.0).all() and (gate_batch <= 1.0).all()
    assert (gate_batch[1] == 1.0).all(), "Continuous voiced row must stay 1.0"
    assert (gate_batch[2] == 0.0).all(), "Silent row must stay 0.0"
    diffs_b = gate_batch[:, 1:] - gate_batch[:, :-1]
    assert diffs_b.abs().max().item() <= (1.0 / hop) + 1e-6


def test_vocoder_synthesis():
    cfg = Config()
    model = TinyVocaZh(cfg)
    frames = 6
    lengths = torch.tensor([frames])
    hidden = torch.randn(1, frames, cfg.channels)
    f0 = torch.full((1, frames), 200.0)
    # Test without voiced gate
    wave = model.vocoder(hidden, f0, lengths)
    assert wave.shape == (1, frames * cfg.hop)
    assert torch.isfinite(wave).all()

    # Test with voiced gate
    voiced = torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
    wave_gated = model.vocoder(hidden, f0, lengths, voiced=voiced)
    assert wave_gated.shape == (1, frames * cfg.hop)
    assert torch.isfinite(wave_gated).all()

    # Test with timbre_tilt (both mature female boost and young girl brightness)
    wave_tilt_pos = model.vocoder(hidden, f0, lengths, timbre_tilt=0.35)
    assert torch.isfinite(wave_tilt_pos).all()
    wave_tilt_neg = model.vocoder(hidden, f0, lengths, timbre_tilt=-0.52)
    assert torch.isfinite(wave_tilt_neg).all()

    # Spectral tilt shift verification: positive tilt (+0.35) shifts energy to lower frequencies vs negative tilt (-0.52)
    fft_pos = torch.fft.rfft(wave_tilt_pos)
    fft_neg = torch.fft.rfft(wave_tilt_neg)
    mid = min(fft_pos.shape[-1], fft_neg.shape[-1]) // 4
    low_pos = (fft_pos[0, :mid].abs().sum() / fft_pos[0].abs().sum().clamp_min(1e-6)).item()
    low_neg = (fft_neg[0, :mid].abs().sum() / fft_neg[0].abs().sum().clamp_min(1e-6)).item()
    assert low_pos > low_neg, f"Expected low_pos ({low_pos:.4f}) > low_neg ({low_neg:.4f})"

    # Pure unvoiced noise excitation
    wave_unvoiced = model.vocoder(hidden, f0, lengths, voiced=torch.zeros(1, frames))
    assert wave_unvoiced.shape == (1, frames * cfg.hop) and torch.isfinite(wave_unvoiced).all()
    noise_fixed = torch.randn(1, frames * cfg.hop, generator=torch.Generator().manual_seed(123))
    unv_pos = model.vocoder(hidden, f0, lengths, noise=noise_fixed, voiced=torch.zeros(1, frames), timbre_tilt=0.35)
    unv_neg = model.vocoder(hidden, f0, lengths, noise=noise_fixed, voiced=torch.zeros(1, frames), timbre_tilt=-0.52)
    fft_unv_pos = torch.fft.rfft(unv_pos)
    fft_unv_neg = torch.fft.rfft(unv_neg)
    low_unv_pos = (fft_unv_pos[0, :mid].abs().sum() / fft_unv_pos[0].abs().sum().clamp_min(1e-6)).item()
    low_unv_neg = (fft_unv_neg[0, :mid].abs().sum() / fft_unv_neg[0].abs().sum().clamp_min(1e-6)).item()
    assert low_unv_pos > low_unv_neg, f"Expected unvoiced low_pos ({low_unv_pos:.4f}) > low_neg ({low_unv_neg:.4f})"

    # All 4 personas vocoder synthesis and waveform separation
    from tiny_voca_zh.infer import VOICE_PROFILES
    persona_waves = {}
    for spk, target_hz in [("F1", 245.0), ("M1", 180.0), ("F2", 185.0), ("F3", 285.0)]:
        prof = VOICE_PROFILES[spk]
        w_spk = model.vocoder(
            hidden,
            torch.full((1, frames), target_hz),
            lengths,
            voiced=torch.ones(1, frames),
            timbre_tilt=prof.get("timbre_tilt", 0.0)
        )
        assert w_spk.shape == (1, frames * cfg.hop) and torch.isfinite(w_spk).all()
        persona_waves[spk] = w_spk

    # Cosine similarity between F2 (mature) and F3 (young girl) vocoder waveforms
    cos_sim = F.cosine_similarity(persona_waves["F2"], persona_waves["F3"], dim=-1).item()
    assert cos_sim < 0.80, f"Expected distinct waveforms between F2 and F3, got cosine similarity {cos_sim:.4f}"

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
    assert "pitch" in info

    wave_tilt, _, info_tilt = model.synthesize(tokens, stress, lengths, speakers, timbre_tilt=0.35)
    assert torch.isfinite(wave_tilt).all()
    assert "pitch" in info_tilt

def test_model_synthesize_all_speakers_and_batching():
    cfg = Config()
    model = TinyVocaZh(cfg).eval()

    p = phonemize("测试多发音人与批量合成。")
    tokens_single = torch.tensor([p.ids])
    stress_single = torch.tensor([p.stress])
    lengths_single = torch.tensor([len(p)])

    for spk_id, spk_name in enumerate(cfg.speakers):
        speakers = torch.tensor([spk_id])
        wave, wave_len, info = model.synthesize(tokens_single, stress_single, lengths_single, speakers)
        assert wave.ndim == 2 and wave.shape[0] == 1
        assert wave_len.item() > 0
        assert torch.isfinite(wave).all()

    b = len(cfg.speakers)
    tokens_batch = tokens_single.repeat(b, 1)
    stress_batch = stress_single.repeat(b, 1)
    lengths_batch = lengths_single.repeat(b)
    speakers_batch = torch.arange(b)

    waves_batch, lens_batch, info_batch = model.synthesize(tokens_batch, stress_batch, lengths_batch, speakers_batch)
    assert waves_batch.shape[0] == b
    assert lens_batch.shape[0] == b
    assert torch.isfinite(waves_batch).all()

    with pytest.raises(Exception):
        model.synthesize(tokens_single, stress_single, lengths_single, torch.tensor([b]))

    # Heterogeneous sentence lengths and multi-speaker batching across (F1, M1, F2, F3)
    cfg_4spk = Config(speakers=("F1", "M1", "F2", "F3"))
    model_4spk = TinyVocaZh(cfg_4spk).eval()
    dialogues = [
        "你好，我是女声主播。",
        "早上好，今天天气真不错！",
        "职场如战场，决策需要理智与远见。",
        "今天天气真好呀，微风轻拂，我们一起去公园散步吧！"
    ]
    phones_list = [phonemize(t) for t in dialogues]
    max_len = max(len(p) for p in phones_list)
    tokens_het = torch.zeros(4, max_len, dtype=torch.long)
    stress_het = torch.zeros(4, max_len, dtype=torch.long)
    lengths_het = torch.tensor([len(p) for p in phones_list], dtype=torch.long)
    for idx, p in enumerate(phones_list):
        tokens_het[idx, :len(p)] = torch.tensor(p.ids)
        stress_het[idx, :len(p)] = torch.tensor(p.stress)
    speakers_het = torch.arange(4, dtype=torch.long)
    waves_het, lens_het, _ = model_4spk.synthesize(tokens_het, stress_het, lengths_het, speakers_het)
    assert waves_het.shape[0] == 4
    assert lens_het.shape[0] == 4
    assert torch.isfinite(waves_het).all()
    assert all(l > 0 for l in lens_het.tolist())

def test_phonetic_voicing_constraints():
    cfg = Config()
    model = TinyVocaZh(cfg).eval()
    # Verify sonorants and core vowels are in voiced_tokens
    for s in ("m", "n", "l", "r", "y", "w", "a", "o", "e", "i", "u", "v", "ir", "iz", "er"):
        assert model.voiced_tokens[SYMBOL_TO_ID[s]].item() is True
        assert model.unvoiced_tokens[SYMBOL_TO_ID[s]].item() is False

    # Verify unvoiced consonants (stops, affricates, fricatives)
    for c in ("b", "p", "f", "d", "t", "g", "k", "h", "j", "q", "x", "zh", "ch", "sh", "z", "c", "s"):
        assert model.unvoiced_tokens[SYMBOL_TO_ID[c]].item() is True
        assert model.voiced_tokens[SYMBOL_TO_ID[c]].item() is False

    # Verify punctuation inventory
    for p_sym in (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…"):
        assert model.punct_tokens[SYMBOL_TO_ID[p_sym]].item() is True
    # Run synthesize with raw negative prosody prediction
    model.prosody_head.bias.data[1] = -10.0  # Force unvoiced logits
    p = phonemize("你好，测试。")
    tokens = torch.tensor([p.ids])
    stress = torch.tensor([p.stress])
    lengths = torch.tensor([len(p)])
    for idx, spk in enumerate(("F1", "M1", "F2", "F3")):
        speakers = torch.tensor([idx])
        _, _, info = model.synthesize(tokens, stress, lengths, speakers, voiced_vowels=True)

        # Vowel and sonorant frames must be clamped >= 2.0
        prosody = info["prosody"]
        ends = info["durations"].cumsum(1)
        frame = torch.arange(prosody.shape[1])[None]
        owner = torch.searchsorted(ends, frame, right=True).clamp(max=tokens.shape[1] - 1)
        is_voiced = model.voiced_tokens[tokens].gather(1, owner)
        is_unvoiced = model.unvoiced_tokens[tokens].gather(1, owner)

        assert (prosody[..., 1][is_voiced] >= 2.0).all(), f"Sonorants must be voiced for {spk}"
        assert (prosody[..., 1][is_unvoiced] <= -2.0).all(), f"Consonants must be unvoiced for {spk}"
def test_widen_pitch_persona_dynamics():
    prosody = torch.zeros(1, 10, 3)
    prosody[0, :, 0] = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    prosody[0, 2:8, 1] = 3.0  # frames 2..7 voiced
    prosody[0, :2, 1] = -3.0
    prosody[0, 8:, 1] = -3.0

    frame_mask = torch.ones(1, 10, dtype=torch.bool)
    frame_mask[0, 9] = False  # frame 9 masked

    # 1. Pitch range 1.0 (identity)
    res_1 = TinyVocaZh.widen_pitch(prosody, frame_mask, pitch_range=1.0)
    assert torch.equal(res_1, prosody)

    # 2. Young girl / 少女 (F3) dynamics with pitch_range=1.20
    res_f3 = TinyVocaZh.widen_pitch(prosody, frame_mask, pitch_range=1.20)
    voiced = (prosody[..., 1] > 0) & frame_mask
    orig_voiced = prosody[..., 0][voiced]
    f3_voiced = res_f3[..., 0][voiced]
    assert torch.allclose(orig_voiced.mean(), f3_voiced.mean(), atol=1e-6), "Voiced mean pitch must be preserved"
    assert abs(float(f3_voiced.std() / orig_voiced.std()) - 1.20) < 1e-4, "Pitch std must scale by 1.20 for F3"

    # 3. Mature female / 御姐 (F2) dynamics with pitch_range=0.95
    res_f2 = TinyVocaZh.widen_pitch(prosody, frame_mask, pitch_range=0.95)
    f2_voiced = res_f2[..., 0][voiced]
    assert torch.allclose(orig_voiced.mean(), f2_voiced.mean(), atol=1e-6), "Voiced mean pitch must be preserved"
    assert abs(float(f2_voiced.std() / orig_voiced.std()) - 0.95) < 1e-4, "Pitch std must scale by 0.95 for F2"

    # Masked frame remains zeroed
    assert (res_f3[0, 9] == 0.0).all()
def test_pitch_wobble_and_jitter():
    import math
    shape = (1, 200)
    seed = 100
    semitones = 0.5

    wobble = TinyVocaZh.pitch_wobble(shape, semitones, seed, "cpu")
    assert wobble.shape == shape
    assert torch.isfinite(wobble).all()
    # Zero-centered perturbation
    assert abs(wobble.mean().item()) < 0.05
    # Standard deviation matches semitone scaling: semitones * ln(2) / 12
    expected_std = semitones * math.log(2) / 12
    assert abs(wobble.std().item() - expected_std) < 0.01

    # Determinism with fixed seed
    wobble2 = TinyVocaZh.pitch_wobble(shape, semitones, seed, "cpu")
    assert torch.equal(wobble, wobble2)

    # Different seed yields different contour
    wobble3 = TinyVocaZh.pitch_wobble(shape, semitones, seed + 1, "cpu")
    assert not torch.equal(wobble, wobble3)

    # Zero semitones yields exact zeros
    wobble_zero = TinyVocaZh.pitch_wobble(shape, 0.0, seed, "cpu")
    assert torch.equal(wobble_zero, torch.zeros(shape))

    # Free-running synthesize integration with pitch_jitter
    cfg = Config()
    model = TinyVocaZh(cfg).eval()
    p = phonemize("微抖动自然度测试。")
    tokens = torch.tensor([p.ids])
    stress = torch.tensor([p.stress])
    lengths = torch.tensor([len(p)])
    for spk_idx, spk_name in enumerate(("F1", "M1", "F2", "F3")):
        speakers = torch.tensor([spk_idx])
        wave_clean, _, _ = model.synthesize(tokens, stress, lengths, speakers, pitch_jitter=0.0, seed=42)
        wave_jitter, _, _ = model.synthesize(tokens, stress, lengths, speakers, pitch_jitter=0.4, seed=42)
        wave_jitter_rep, _, _ = model.synthesize(tokens, stress, lengths, speakers, pitch_jitter=0.4, seed=42)
        assert torch.isfinite(wave_clean).all(), f"Failed finite clean wave for {spk_name}"
        assert torch.isfinite(wave_jitter).all(), f"Failed finite jitter wave for {spk_name}"
        assert not torch.equal(wave_clean, wave_jitter), f"Jitter must perturb waveform for {spk_name}"
        assert torch.equal(wave_jitter, wave_jitter_rep), f"Jitter must be strictly deterministic with fixed seed for {spk_name}"

def test_pause_gate_silences_non_phone_frames():
    torch.manual_seed(42)
    cfg = Config()
    model = TinyVocaZh(cfg).eval()
    # Force non-phone pause tokens (<bos>, ',', '.', <eos>) to be present with 6 frames each
    model.duration.out.bias.data[0] = 2.0
    model.duration.out.bias.data[1] = 2.0

    p = phonemize("你好，世界。")
    tokens = torch.tensor([p.ids])
    stress = torch.tensor([p.stress])
    lengths = torch.tensor([len(p)])
    for spk_id in range(len(cfg.speakers)):
        speakers = torch.tensor([spk_id])
        wave, _, info = model.synthesize(tokens, stress, lengths, speakers)
        durs = info["durations"][0]
        bos_samples = int(durs[0].item()) * cfg.hop
        eos_samples = int(durs[-1].item()) * cfg.hop
        assert wave[0, :bos_samples - cfg.hop].abs().max().item() == 0.0
        assert wave[0, -eos_samples + cfg.hop:].abs().max().item() == 0.0
    # Test with custom 4-speaker configuration ("F1", "M1", "F2", "F3")
    cfg_4spk = Config(speakers=("F1", "M1", "F2", "F3"))
    model_4spk = TinyVocaZh(cfg_4spk).eval()
    model_4spk.duration.out.bias.data[0] = 2.0
    model_4spk.duration.out.bias.data[1] = 2.0
    for spk_id in range(4):
        wave_4, _, info_4 = model_4spk.synthesize(tokens, stress, lengths, torch.tensor([spk_id]))
        durs_4 = info_4["durations"][0]
        bos_samples_4 = int(durs_4[0].item()) * cfg_4spk.hop
        eos_samples_4 = int(durs_4[-1].item()) * cfg_4spk.hop
        assert wave_4[0, :bos_samples_4 - cfg_4spk.hop].abs().max().item() == 0.0
        assert wave_4[0, -eos_samples_4 + cfg_4spk.hop:].abs().max().item() == 0.0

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

    wave_high, _, _ = model.synthesize(tokens, stress, lengths, speakers, pitch_shift=0.1165)
    wave_low, _, _ = model.synthesize(tokens, stress, lengths, speakers, pitch_shift=-0.3036)
    assert torch.isfinite(wave_high).all()
    assert torch.isfinite(wave_low).all()

    # Test timbre_tilt: mature female (御姐音, +0.35) and young girl (少女音, -0.52)
    wave_yujie, _, details_y = model.synthesize(tokens, stress, lengths, speakers, pitch_shift=-0.3036, timbre_tilt=0.35)
    wave_shaonv, _, details_s = model.synthesize(tokens, stress, lengths, speakers, pitch_shift=0.1165, timbre_tilt=-0.52)
    assert torch.isfinite(wave_yujie).all()
    assert torch.isfinite(wave_shaonv).all()

    # Pitch invariant: young girl (少女音) has significantly higher F0 than mature female (御姐音)
    f0_y = float(torch.median(model.frequency(details_y["pitch"])))
    f0_s = float(torch.median(model.frequency(details_s["pitch"])))
    assert f0_s > f0_y * 1.35, f"Expected F3 ({f0_s:.1f}Hz) > 1.35 * F2 ({f0_y:.1f}Hz)"
    # Frequency energy verification: 御姐音 has higher low-frequency energy ratio than 少女音
    fft_y = torch.fft.rfft(wave_yujie)
    fft_s = torch.fft.rfft(wave_shaonv)
    mid = min(fft_y.shape[-1], fft_s.shape[-1]) // 4
    low_ratio_y = (fft_y[0, :mid].abs().sum() / fft_y[0].abs().sum().clamp_min(1e-6)).item()
    low_ratio_s = (fft_s[0, :mid].abs().sum() / fft_s[0].abs().sum().clamp_min(1e-6)).item()
    assert low_ratio_y > low_ratio_s
def test_persona_speed_and_pitch_monotonicity():
    from tiny_voca_zh.infer import DEFAULT_WEIGHTS, load_model, speak

    cfg = Config()
    if DEFAULT_WEIGHTS.exists():
        model = load_model(DEFAULT_WEIGHTS, "cpu")
    else:
        model = TinyVocaZh(cfg).eval()
        model.duration.out.bias.data[0] = 2.0

    text = "多发音人语速与音高单调性验证。"
    for voice in ("F1", "M1", "F2", "F3"):
        w_fast, _, _ = speak(model, text, voice=voice, speed=1.4)
        w_norm, _, _ = speak(model, text, voice=voice, speed=1.0)
        w_slow, _, _ = speak(model, text, voice=voice, speed=0.7)

        assert torch.isfinite(w_fast).all()
        assert torch.isfinite(w_norm).all()
        assert torch.isfinite(w_slow).all()
        assert len(w_fast) < len(w_norm) < len(w_slow), f"Speed monotonicity violated for {voice}"

    if DEFAULT_WEIGHTS.exists():
        f0_mid_map = {}
        for voice in ("F1", "M1", "F2", "F3"):
            _, _, d_low = speak(model, text, voice=voice, pitch_shift=-0.2)
            _, _, d_mid = speak(model, text, voice=voice, pitch_shift=0.0)
            _, _, d_high = speak(model, text, voice=voice, pitch_shift=0.2)

            f0_low = float(torch.median(model.frequency(d_low["pitch"])))
            f0_mid = float(torch.median(model.frequency(d_mid["pitch"])))
            f0_high = float(torch.median(model.frequency(d_high["pitch"])))

            assert f0_low < f0_mid < f0_high, f"Pitch shift monotonicity violated for {voice}"
            f0_mid_map[voice] = f0_mid

        # Verify distinct persona pitch hierarchy:
        # F2 (御姐, ~188 Hz) is lowest, F3 (少女, ~286 Hz) is highest
        assert f0_mid_map["F2"] < f0_mid_map["M1"]
        assert f0_mid_map["F2"] < f0_mid_map["F1"]
        assert f0_mid_map["F3"] > f0_mid_map["F1"]
        assert f0_mid_map["F3"] > f0_mid_map["F2"] * 1.35
def test_legacy_warm_start_seeds_changed_embeddings_and_vocoder():
    symbols = ["<pad>", "<bos>", "<eos>", "<sp>", "<unk>", ",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…"]
    symbols.extend(sorted({ipa for source in LEGACY_IPA_SOURCES.values() for ipa in source}))
    legacy = TinyVocaZh(Config(vocab_size=len(symbols), num_stress=3, speakers=("F2", "M2")))
    legacy_ids = {symbol: index for index, symbol in enumerate(symbols)}
    with torch.no_grad():
        legacy.tokens.weight.copy_(torch.arange(len(symbols), dtype=torch.float32)[:, None].expand_as(legacy.tokens.weight))
        legacy.stress.weight.copy_(torch.arange(3, dtype=torch.float32)[:, None].expand_as(legacy.stress.weight))
        legacy.voices.weight.copy_(torch.tensor([[10.0], [20.0]]).expand_as(legacy.voices.weight))
        legacy.frame_voices.weight.copy_(torch.tensor([[30.0], [40.0]]).expand_as(legacy.frame_voices.weight))

    target = TinyVocaZh(Config())
    report = apply_legacy_warm_start(target, {
        "config": {"speakers": ("F2", "M2")},
        "frontend": {"symbols": symbols},
        "model": legacy.state_dict(),
    })

    assert report.token_rows == len(target.tokens.weight)
    assert torch.equal(target.tokens.weight[SYMBOL_TO_ID["b"]], legacy.tokens.weight[legacy_ids["b"]])
    assert torch.equal(target.tokens.weight[SYMBOL_TO_ID["ian"]], legacy.tokens.weight[[legacy_ids["j"], legacy_ids["ɛ"], legacy_ids["n"]]].mean(0))
    assert torch.equal(target.tokens.weight[SYMBOL_TO_ID["ir"]], legacy.tokens.weight[legacy_ids["ᵻ"]])
    assert torch.equal(target.stress.weight[4], legacy.stress.weight[1])
    assert torch.equal(target.stress.weight[3], legacy.stress.weight[2])
    assert torch.equal(target.voices.weight[0], legacy.voices.weight[0])
    assert torch.equal(target.frame_voices.weight[1], legacy.frame_voices.weight[1])
    assert torch.equal(target.vocoder.harmonic.weight, legacy.vocoder.harmonic.weight)

    # Test target with F3 in speakers ("F1", "M1", "F2", "F3")
    target_4spk = TinyVocaZh(Config(speakers=("F1", "M1", "F2", "F3")))
    apply_legacy_warm_start(target_4spk, {
        "config": {"speakers": ("F2", "M2")},
        "frontend": {"symbols": symbols},
        "model": legacy.state_dict(),
    })
    # All 4 target speakers (F1, M1, F2, F3) correctly mapped from legacy F2 / M2
    assert torch.equal(target_4spk.voices.weight[0], legacy.voices.weight[0])  # F1 -> legacy F2
    assert torch.equal(target_4spk.frame_voices.weight[0], legacy.frame_voices.weight[0])
    assert torch.equal(target_4spk.voices.weight[1], legacy.voices.weight[1])  # M1 -> legacy M2
    assert torch.equal(target_4spk.frame_voices.weight[1], legacy.frame_voices.weight[1])
    assert torch.equal(target_4spk.voices.weight[2], legacy.voices.weight[0])  # F2 -> legacy F2
    assert torch.equal(target_4spk.frame_voices.weight[2], legacy.frame_voices.weight[0])
    assert torch.equal(target_4spk.voices.weight[3], legacy.voices.weight[0])  # F3 -> legacy F2
    assert torch.equal(target_4spk.frame_voices.weight[3], legacy.frame_voices.weight[0])
    set_vocoder_trainable(target, False)
    assert not any(parameter.requires_grad for parameter in target.vocoder.parameters())
    set_vocoder_trainable(target, True)
    assert all(parameter.requires_grad for parameter in target.vocoder.parameters())


def test_legacy_warm_start_validation_and_disk_loading(tmp_path):
    import pytest
    from tiny_voca_zh.warm_start import (
        LEGACY_IPA_SOURCES, apply_legacy_warm_start, load_legacy_warm_start, WarmStartReport
    )

    symbols = ["<pad>", "<bos>", "<eos>", "<sp>", "<unk>", ",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…"]
    symbols.extend(sorted({ipa for source in LEGACY_IPA_SOURCES.values() for ipa in source}))
    legacy = TinyVocaZh(Config(vocab_size=len(symbols), num_stress=3, speakers=("F2", "M2")))
    target = TinyVocaZh(Config(speakers=("F1", "M1", "F2", "F3")))

    valid_ckpt = {
        "config": {"speakers": ("F2", "M2")},
        "frontend": {"symbols": symbols},
        "model": legacy.state_dict(),
    }

    # 1. Disk loading via load_legacy_warm_start
    ckpt_file = tmp_path / "legacy_ckpt.pt"
    torch.save(valid_ckpt, ckpt_file)
    report = load_legacy_warm_start(target, ckpt_file)
    assert isinstance(report, WarmStartReport)
    assert report.source == str(ckpt_file)
    assert report.token_rows == len(target.tokens.weight)

    # 2. Checkpoint model state not a mapping
    with pytest.raises(ValueError, match="checkpoint model state must be a mapping"):
        apply_legacy_warm_start(target, {"model": [1, 2, 3]})

    # 3. Missing frontend.symbols
    with pytest.raises(ValueError, match="must include frontend.symbols"):
        apply_legacy_warm_start(target, {"model": legacy.state_dict()})

    # 4. Missing tokens.weight
    bad_state = {k: v for k, v in legacy.state_dict().items() if k != "tokens.weight"}
    with pytest.raises(ValueError, match="has no tokens.weight"):
        apply_legacy_warm_start(target, {"model": bad_state, "frontend": {"symbols": symbols}})

    # 5. Missing config.speakers
    with pytest.raises(ValueError, match="must include config.speakers"):
        apply_legacy_warm_start(target, {"model": legacy.state_dict(), "frontend": {"symbols": symbols}})

    # 6. Missing an embedding table (stress.weight)
    bad_embed = {k: v for k, v in legacy.state_dict().items() if k != "stress.weight"}
    with pytest.raises(ValueError, match="missing an embedding table"):
        apply_legacy_warm_start(target, {"model": bad_embed, "frontend": {"symbols": symbols}, "config": {"speakers": ("F2", "M2")}})

    # 7. Insufficient stress rows (< 3)
    bad_stress = dict(legacy.state_dict())
    bad_stress["stress.weight"] = torch.randn(2, 192)
    with pytest.raises(ValueError, match="does not have three stress rows"):
        apply_legacy_warm_start(target, {"model": bad_stress, "frontend": {"symbols": symbols}, "config": {"speakers": ("F2", "M2")}})

    # 8. Missing required legacy speaker
    with pytest.raises(ValueError, match="has no F2 speaker"):
        apply_legacy_warm_start(target, {"model": legacy.state_dict(), "frontend": {"symbols": symbols}, "config": {"speakers": ("M2",)}})

def test_vocoder_uses_target_pitch_during_training():
    class PitchRecorder(torch.nn.Module):
        def __init__(self, hop):
            super().__init__()
            self.hop = hop
            self.f0 = None

        def forward(self, hidden, f0, lengths, noise=None, phase=None, **kwargs):
            self.f0 = f0.detach().clone()
            return hidden[..., 0].repeat_interleave(self.hop, dim=1) * 0

    import math
    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    system = TrainingSystem(cfg).eval()
    recorder = PitchRecorder(system.model.config.hop)
    system.model.vocoder = recorder
    frames = 5
    prosodies = torch.tensor([
        [[math.log(245.0 / cfg.pitch_reference_hz), 1.0, 0.0]] * frames,  # F1
        [[math.log(180.0 / cfg.pitch_reference_hz), 1.0, 0.0]] * frames,  # M1
        [[math.log(185.0 / cfg.pitch_reference_hz), 1.0, 0.0]] * frames,  # F2
        [[math.log(285.0 / cfg.pitch_reference_hz), 1.0, 0.0]] * frames,  # F3
    ], dtype=torch.float32)
    batch = {
        "tokens": torch.tensor([[SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["<eos>"]]] * 4),
        "stress": torch.zeros(4, 3, dtype=torch.long),
        "token_lengths": torch.tensor([3] * 4),
        "speakers": torch.arange(4),
        "durations": torch.tensor([[1, 3, 1]] * 4),
        "prosody": prosodies,
        "pitch_trusted": torch.ones(4, frames),
        "mel": torch.zeros(4, frames, system.model.config.n_mels),
        "wave": torch.zeros(4, frames * system.model.config.hop),
    }

    expected = system.model.frequency(batch["prosody"][..., 0])
    system.objective(batch, teacher_probability=0.0, random_phase=False)
    assert torch.allclose(recorder.f0, expected)
    assert recorder.f0.shape == (4, frames)
    assert abs(recorder.f0[0, 0].item() - 245.0) < 1e-3
    assert abs(recorder.f0[1, 0].item() - 180.0) < 1e-3
    assert abs(recorder.f0[2, 0].item() - 185.0) < 1e-3
    assert abs(recorder.f0[3, 0].item() - 285.0) < 1e-3
def test_predict_durations_clamps_punctuation():
    torch.manual_seed(42)
    model = TinyVocaZh(Config()).eval()
    model.duration.out.bias.data[0] = 3.0
    tokens = torch.tensor([[SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["b"], SYMBOL_TO_ID[","], SYMBOL_TO_ID["<eos>"]]])
    mask = torch.ones_like(tokens, dtype=torch.bool)
    hidden = torch.randn(1, 5, model.config.channels)

    # Monotonic speed scaling: faster speed produces fewer frames
    durs_norm = model.predict_durations(hidden, mask, tokens, speed=1.0)
    durs_fast = model.predict_durations(hidden, mask, tokens, speed=2.0)
    durs_slow = model.predict_durations(hidden, mask, tokens, speed=0.5)
    assert durs_fast.sum() < durs_norm.sum() < durs_slow.sum()

    # Punctuation clamping: slow speed would allocate ~56 frames to comma, clamped to max_punct_frames
    durs_clamped = model.predict_durations(hidden, mask, tokens, speed=0.5, max_punct_frames=15)
    comma_idx = 3
    assert durs_clamped[0, comma_idx] == 15
    assert durs_slow[0, comma_idx] > 15

    # Batched inputs with variable lengths and padding masks
    toks_b = torch.tensor([
        [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID[","], SYMBOL_TO_ID["b"], SYMBOL_TO_ID["<eos>"]],
        [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["c"], SYMBOL_TO_ID["<eos>"], 0, 0],
    ])
    mask_b = torch.tensor([
        [True, True, True, True, True],
        [True, True, True, False, False],
    ])
    hidden_b = torch.randn(2, 5, model.config.channels)
    durs_b = model.predict_durations(hidden_b, mask_b, toks_b, speed=1.0, max_punct_frames=20)
    assert durs_b.shape == (2, 5)
    assert (durs_b[1, ~mask_b[1]] == 0).all(), "Padded positions must have strictly zero duration"
    # Phoneme tokens within mask must always have at least 1 frame
    phone_mask_0 = model.phone_tokens[toks_b[0]] & mask_b[0]
    phone_mask_1 = model.phone_tokens[toks_b[1]] & mask_b[1]
    assert (durs_b[0][phone_mask_0] >= 1).all()
    assert (durs_b[1][phone_mask_1] >= 1).all()
    # Punctuation within mask must obey max_punct_frames clamping
    punct_mask_0 = model.punct_tokens[toks_b[0]] & mask_b[0]
    assert (durs_b[0][punct_mask_0] <= 20).all()

def test_quick_train_demo_cli(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.quick_train_demo import main as demo_main

    out_ckpt = tmp_path / "test_demo.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quick_train_demo",
            "--steps", "2",
            "--output", str(out_ckpt),
            "--voices", "F1,M1,F2,F3",
        ],
    )
    demo_main()
    assert out_ckpt.exists()
    assert out_ckpt.stat().st_size > 1_000_000

    ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    assert "model" in ckpt
    assert "config" in ckpt
    assert tuple(ckpt["config"]["speakers"]) == ("F1", "M1", "F2", "F3")
    assert ckpt["model"]["voices.weight"].shape == (4, 192)
    assert ckpt["model"]["frame_voices.weight"].shape == (4, 192)
    from tiny_voca_zh.infer import load_model, speak_text
    demo_model = load_model(out_ckpt, device="cpu")
    w_f2, utts_f2 = speak_text(demo_model, "成熟御姐试听。", voice="F2")
    w_f3, utts_f3 = speak_text(demo_model, "灵动少女试听。", voice="F3")
    assert len(w_f2) > 0 and torch.isfinite(w_f2).all()
    assert len(w_f3) > 0 and torch.isfinite(w_f3).all()
    assert len(utts_f2) == 1 and len(utts_f3) == 1
    # Test speaker alias resolution and device option
    out_alias_ckpt = tmp_path / "test_demo_alias.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quick_train_demo",
            "--steps", "1",
            "--output", str(out_alias_ckpt),
            "--voices", "御姐,少女",
            "--device", "cpu",
        ],
    )
    demo_main()
    assert out_alias_ckpt.exists()
    ckpt_alias = torch.load(out_alias_ckpt, map_location="cpu", weights_only=True)
    assert tuple(ckpt_alias["config"]["speakers"]) == ("F2", "F3")
    assert ckpt_alias["model"]["voices.weight"].shape == (2, 192)
def test_spectral_loss_and_discriminators():
    from tiny_voca_zh.losses import (
        SpectralLoss, Discriminators, discriminator_loss, generator_gan_loss
    )

    wave_tgt = torch.randn(2, 24000)
    wave_pred = wave_tgt + 0.1 * torch.randn(2, 24000)
    lengths = torch.tensor([24000, 24000])

    spec_loss = SpectralLoss(sample_rate=24000)
    total_stft, mel_l1 = spec_loss(wave_pred, wave_tgt, lengths)
    assert torch.isfinite(total_stft) and total_stft.item() > 0.0
    assert torch.isfinite(mel_l1) and mel_l1.item() > 0.0

    # Self-reconstruction loss should be zero
    total_zero, mel_zero = spec_loss(wave_tgt, wave_tgt, lengths)
    assert total_zero.item() < 1e-6
    assert mel_zero.item() < 1e-6

    # Waveform discriminators
    disc = Discriminators()
    real_out = disc(wave_tgt)
    fake_out = disc(wave_pred)
    assert len(real_out) == len(disc.networks)
    assert len(fake_out) == len(disc.networks)
    assert len(disc.networks) == 8
    periods = [net.period for net in disc.networks[:5]]
    assert periods == [2, 3, 5, 7, 11]
    scales = [(net.fft, net.hop) for net in disc.networks[5:]]
    assert scales == [(512, 128), (1024, 256), (2048, 512)]

    d_loss = discriminator_loss(real_out, fake_out)
    adv_loss, fm_loss = generator_gan_loss(real_out, fake_out)
    assert torch.isfinite(d_loss) and d_loss.item() > 0.0
    assert torch.isfinite(adv_loss) and adv_loss.item() > 0.0
    assert torch.isfinite(fm_loss) and fm_loss.item() > 0.0
def test_losses_and_discriminators_multi_persona():
    from tiny_voca_zh.infer import speak
    from tiny_voca_zh.losses import (
        SpectralLoss, Discriminators, discriminator_loss, generator_gan_loss
    )

    torch.manual_seed(42)
    cfg = Config()
    model = TinyVocaZh(cfg).eval()
    spec_loss = SpectralLoss(sample_rate=cfg.sample_rate)
    disc = Discriminators().eval()

    text = "汉语超轻量级语音合成系统测试。"
    voices = ["F1", "M1", "F2", "F3"]
    waves = {}
    for v in voices:
        w, _, _ = speak(model, text, voice=v)
        waves[v] = w
        assert torch.isfinite(w).all()
        assert w.abs().max().item() <= 0.99001

    # STFT & Mel distance between F2 (御姐) and F3 (少女)
    min_f2_f3 = min(len(waves["F2"]), len(waves["F3"]))
    w_f2 = waves["F2"][:min_f2_f3].unsqueeze(0)
    w_f3 = waves["F3"][:min_f2_f3].unsqueeze(0)
    lens_f2_f3 = torch.tensor([min_f2_f3])

    stft_f2_f3, mel_f2_f3 = spec_loss(w_f2, w_f3, lens_f2_f3)
    assert stft_f2_f3.item() > 0.5, f"F2 vs F3 STFT loss too small: {stft_f2_f3.item()}"
    assert mel_f2_f3.item() > 0.3, f"F2 vs F3 Mel loss too small: {mel_f2_f3.item()}"

    # STFT & Mel distance between F2 and F1, F3 and F1
    min_f2_f1 = min(len(waves["F2"]), len(waves["F1"]))
    stft_f2_f1, mel_f2_f1 = spec_loss(waves["F2"][:min_f2_f1].unsqueeze(0), waves["F1"][:min_f2_f1].unsqueeze(0), torch.tensor([min_f2_f1]))
    assert stft_f2_f1.item() > 0.2 and mel_f2_f1.item() > 0.1

    min_f3_f1 = min(len(waves["F3"]), len(waves["F1"]))
    stft_f3_f1, mel_f3_f1 = spec_loss(waves["F3"][:min_f3_f1].unsqueeze(0), waves["F1"][:min_f3_f1].unsqueeze(0), torch.tensor([min_f3_f1]))
    assert stft_f3_f1.item() > 0.2 and mel_f3_f1.item() > 0.1

    # Discriminators across all 4 personas
    for v in voices:
        w = waves[v].unsqueeze(0)
        out = disc(w)
        assert len(out) == 8
        for score, feats in out:
            assert torch.isfinite(score).all()
            assert len(feats) >= 3

    # Cross-persona discriminator & feature matching losses
    d_loss = discriminator_loss(disc(w_f2), disc(w_f3))
    adv_loss, fm_loss = generator_gan_loss(disc(w_f2), disc(w_f3))
    assert torch.isfinite(d_loss) and d_loss.item() > 0.0
    assert torch.isfinite(adv_loss) and adv_loss.item() > 0.0
    assert torch.isfinite(fm_loss) and fm_loss.item() > 0.0

    # Batched heterogeneous variable lengths spectral loss
    b_w1 = torch.cat([waves["F1"], torch.zeros(1000)]).unsqueeze(0)
    b_w2 = waves["F2"][:len(b_w1[0])].unsqueeze(0)
    if b_w2.shape[-1] < b_w1.shape[-1]:
        b_w2 = torch.cat([b_w2, torch.zeros(1, b_w1.shape[-1] - b_w2.shape[-1])], dim=-1)
    b_tgt = torch.cat([b_w1, b_w2], dim=0)
    b_pred = b_tgt + 0.05 * torch.randn_like(b_tgt)
    b_lens = torch.tensor([len(waves["F1"]), len(waves["F2"])])
    b_stft, b_mel = spec_loss(b_pred, b_tgt, b_lens)
    assert torch.isfinite(b_stft) and b_stft.item() > 0.0
    assert torch.isfinite(b_mel) and b_mel.item() > 0.0
def test_training_system_objective_four_speakers_and_crops():
    from tiny_voca_zh.train import TrainingSystem, crops, learning_rate, teacher_probability

    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    system = TrainingSystem(cfg)
    frames = 12
    toks = [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID[","], SYMBOL_TO_ID["b"], SYMBOL_TO_ID["<eos>"]]
    durs = [1, 4, 2, 4, 1]
    t_len = len(toks)

    batch = {
        "tokens": torch.tensor([toks] * 4, dtype=torch.long),
        "stress": torch.zeros(4, t_len, dtype=torch.long),
        "token_lengths": torch.tensor([t_len] * 4, dtype=torch.long),
        "speakers": torch.arange(4, dtype=torch.long),
        "durations": torch.tensor([durs] * 4, dtype=torch.long),
        "prosody": torch.zeros(4, frames, 3),
        "pitch_trusted": torch.ones(4, frames),
        "mel": torch.zeros(4, frames, cfg.n_mels),
        "wave": torch.zeros(4, frames * cfg.hop),
    }
    batch["prosody"][:, :, 1] = 1.0

    loss, terms, out = system.objective(batch, teacher_probability=0.5)
    assert torch.isfinite(loss) and loss.item() > 0.0
    for term_name in ("duration", "pause", "pitch", "voicing", "energy", "mel_head", "stft", "mel"):
        assert term_name in terms
        assert torch.isfinite(terms[term_name])

    loss.backward()
    grad_voices = system.model.voices.weight.grad
    assert grad_voices.shape == (4, 192)
    assert all(g.norm().item() > 0 for g in grad_voices)
    grad_frame_voices = system.model.frame_voices.weight.grad
    assert grad_frame_voices.shape == (4, 192)
    assert all(g.norm().item() > 0 for g in grad_frame_voices)

    # Waveform crops for GAN discriminators
    fake_w = torch.randn(4, frames * cfg.hop)
    real_w = torch.randn(4, frames * cfg.hop)
    lens_w = torch.tensor([frames * cfg.hop] * 4)
    c_fake, c_real, _ = crops(fake_w, real_w, lens_w, size=256, count=2)
    assert c_fake.shape == (8, 256)
    assert c_real.shape == (8, 256)
    # Heterogeneous sentence lengths and multi-speaker dynamic padding across (F1, M1, F2, F3)
    from tiny_voca_zh.losses import Discriminators, discriminator_loss, generator_gan_loss
    system_het = TrainingSystem(cfg)
    tok_seqs = [
        [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID[","], SYMBOL_TO_ID["b"], SYMBOL_TO_ID["<eos>"]],
        [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["n"], SYMBOL_TO_ID["i"], SYMBOL_TO_ID["h"], SYMBOL_TO_ID["ao"], SYMBOL_TO_ID[","], SYMBOL_TO_ID["<eos>"]],
        [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["sh"], SYMBOL_TO_ID["ir"], SYMBOL_TO_ID["<eos>"]],
        [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["j"], SYMBOL_TO_ID["in"], SYMBOL_TO_ID["t"], SYMBOL_TO_ID["ian"], SYMBOL_TO_ID["<eos>"]],
    ]
    dur_seqs = [
        [1, 3, 2, 3, 1],
        [1, 2, 3, 2, 4, 3, 1],
        [1, 2, 4, 1],
        [1, 2, 3, 3, 4, 1],
    ]
    max_toks = max(len(t) for t in tok_seqs)
    max_f = max(sum(d) for d in dur_seqs)
    b_tokens = torch.zeros(4, max_toks, dtype=torch.long)
    b_durations = torch.zeros(4, max_toks, dtype=torch.long)
    b_stress = torch.zeros(4, max_toks, dtype=torch.long)
    b_token_lens = torch.tensor([len(t) for t in tok_seqs], dtype=torch.long)
    b_frame_lens = torch.tensor([sum(d) for d in dur_seqs], dtype=torch.long)

    for idx in range(4):
        b_tokens[idx, :len(tok_seqs[idx])] = torch.tensor(tok_seqs[idx])
        b_durations[idx, :len(dur_seqs[idx])] = torch.tensor(dur_seqs[idx])

    b_prosody = torch.zeros(4, max_f, 3)
    b_prosody[:, :, 1] = 1.0
    b_pitch_trusted = torch.zeros(4, max_f)
    for idx, fl in enumerate(b_frame_lens):
        b_pitch_trusted[idx, :fl] = 1.0

    het_batch = {
        "tokens": b_tokens,
        "stress": b_stress,
        "token_lengths": b_token_lens,
        "speakers": torch.arange(4, dtype=torch.long),
        "durations": b_durations,
        "prosody": b_prosody,
        "pitch_trusted": b_pitch_trusted,
        "mel": torch.zeros(4, max_f, cfg.n_mels),
        "wave": torch.zeros(4, max_f * cfg.hop),
    }

    het_loss, het_terms, het_out = system_het.objective(het_batch, teacher_probability=0.0)
    assert torch.isfinite(het_loss) and het_loss.item() > 0.0
    het_loss.backward()
    assert all(g.norm().item() > 0 for g in system_het.model.voices.weight.grad)

    disc_het = Discriminators()
    c_f, c_r, _ = crops(het_out["wave"], het_batch["wave"], b_frame_lens * cfg.hop, size=1024, count=2)
    assert c_f.shape == (8, 1024) and c_r.shape == (8, 1024)
    d_loss_h = discriminator_loss(disc_het(c_r), disc_het(c_f))
    adv_loss_h, fm_loss_h = generator_gan_loss(disc_het(c_r), disc_het(c_f))
    assert torch.isfinite(d_loss_h) and torch.isfinite(adv_loss_h) and torch.isfinite(fm_loss_h)

    # Learning rate schedule
    lr_0 = learning_rate(0, base=1e-3, warmup=100, half_life=1000)
    lr_100 = learning_rate(100, base=1e-3, warmup=100, half_life=1000)
    lr_1100 = learning_rate(1100, base=1e-3, warmup=100, half_life=1000)
    assert lr_0 < lr_100
    assert abs(lr_1100 - lr_100 * 0.5) < 1e-5

    # Teacher probability decay schedule
    assert teacher_probability(0, hold=200, ramp=1000, final=0.1) == 1.0
    assert teacher_probability(200, hold=200, ramp=1000, final=0.1) == 1.0
    assert abs(teacher_probability(700, hold=200, ramp=1000, final=0.1) - 0.55) < 1e-5
    assert abs(teacher_probability(1200, hold=200, ramp=1000, final=0.1) - 0.1) < 1e-5
    assert teacher_probability(2000, hold=200, ramp=1000, final=0.1) == 0.1

    # Crops boundary size clamping when requested size exceeds shortest utterance
    c_clamp_fake, c_clamp_real, _ = crops(
        torch.randn(2, 500), torch.randn(2, 500), torch.tensor([300, 450]), size=600, count=2
    )
    assert c_clamp_fake.shape == (4, 300)
    assert c_clamp_real.shape == (4, 300)
def test_training_validation_and_listening_samples(tmp_path):
    import soundfile as sf
    from tiny_voca_zh.train import (
        TrainingSystem, evaluate_validation, generate_listening_samples, VALIDATION_SENTENCES
    )

    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    system = TrainingSystem(cfg).train()

    class MockDataset:
        def __init__(self, c):
            self.c = c
            self.speakers = [0, 1, 2, 3] * 4
            self.lengths = [12] * len(self.speakers)
            p = phonemize("测试多发音人验证集评估。")
            self.tokens = torch.tensor(p.ids, dtype=torch.long)
            self.stress = torch.tensor(p.stress, dtype=torch.long)
            self.durations = torch.ones(len(p.ids), dtype=torch.long)
            self.frames = len(p.ids)
            self.mel = torch.zeros(self.frames, c.n_mels)
            self.prosody = torch.zeros(self.frames, 3)
            self.prosody[:, 1] = 1.0
            self.wave = torch.zeros(self.frames * c.hop)
            self.pitch_trusted = torch.ones(self.frames)

        def __len__(self):
            return len(self.speakers)

        def __getitem__(self, idx):
            return {
                "tokens": self.tokens,
                "stress": self.stress,
                "speaker": self.speakers[idx],
                "durations": self.durations,
                "frames": self.frames,
                "mel": self.mel,
                "prosody": self.prosody,
                "wave": self.wave,
                "pitch_trusted": self.pitch_trusted,
            }

    ds = MockDataset(cfg)
    val_metrics = evaluate_validation(system, ds, device="cpu", max_batches=2)
    assert "base_loss" in val_metrics and "mel" in val_metrics and "stft" in val_metrics
    assert system.training is True

    # Listening sample generation across all 4 personas
    samples_out = tmp_path / "train_run"
    generate_listening_samples(system.model, samples_out, step=100)
    assert system.model.training is True

    samples_dir = samples_out / "samples"
    assert samples_dir.exists()
    for voice, _ in VALIDATION_SENTENCES:
        wav_file = samples_dir / f"step_000100_{voice}.wav"
        assert wav_file.exists()
        audio, sr = sf.read(str(wav_file))
        assert sr == cfg.sample_rate
        assert len(audio) > 0
def test_spectral_loss_invariants_and_training_schedules():
    from tiny_voca_zh.losses import (
        masked_mean, mel_filterbank, SpectralLoss
    )
    from tiny_voca_zh.train import masked_std, teacher_probability

    # 1. masked_mean and masked_std
    val = torch.tensor([[1.0, 2.0, 3.0, 100.0]])
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    m_mean = masked_mean(val, mask)
    m_std = masked_std(val, mask)
    assert abs(m_mean.item() - 2.0) < 1e-5
    assert abs(m_std.item() - (2.0 / 3.0) ** 0.5) < 1e-4

    # 2. teacher_probability schedule
    assert teacher_probability(0, hold=1000, ramp=5000, final=0.2) == 1.0
    assert teacher_probability(500, hold=1000, ramp=5000, final=0.2) == 1.0
    p_mid = teacher_probability(3500, hold=1000, ramp=5000, final=0.2)
    assert abs(p_mid - 0.6) < 1e-5
    assert teacher_probability(6000, hold=1000, ramp=5000, final=0.2) == 0.2
    assert teacher_probability(10000, hold=1000, ramp=5000, final=0.2) == 0.2

    # 3. mel_filterbank dimensions and non-negativity
    fb = mel_filterbank(sample_rate=24000, fft=1024, n_mels=80)
    assert fb.shape == (80, 513)
    assert (fb >= 0).all()

    # 4. SpectralLoss identity and positive definiteness
    spectral = SpectralLoss(24000)
    wave = torch.sin(torch.linspace(0, 100, 48000)).unsqueeze(0)
    lengths = torch.tensor([48000])

    stft_0, mel_0 = spectral(wave, wave, lengths)
    assert stft_0.item() < 1e-4
    assert mel_0.item() < 1e-4

    wave_diff = wave + torch.randn_like(wave) * 0.5
    stft_pos, mel_pos = spectral(wave_diff, wave, lengths)
    assert stft_pos.item() > 0.5
    assert mel_pos.item() > 0.5


def test_export_model_and_load_model_frontend_check(tmp_path):
    import pytest
    from tiny_voca_zh.train import export_model
    from tiny_voca_zh.infer import load_model, speak

    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    model = TinyVocaZh(cfg).eval()

    ckpt_path = tmp_path / "model_export.pt"
    export_model(model, ckpt_path, step=12345, annotation="anno_fingerprint_test")
    assert ckpt_path.exists()

    # 1. Successful load with exact config restoration and frontend check
    loaded = load_model(ckpt_path, device="cpu", check_frontend=True)
    assert loaded.config.speakers == ("F1", "M1", "F2", "F3")

    # 2. Synthesis across all 4 voices on loaded model
    for v in ("F1", "M1", "F2", "F3"):
        wave, phones, _ = speak(loaded, "多发音人检查点恢复与合成测试。", voice=v)
        assert len(wave) > 0 and torch.isfinite(wave).all()
        assert len(phones) > 0

    # 3. Frontend fingerprint mismatch raises ValueError when check_frontend=True
    mismatched_ckpt = tmp_path / "mismatched.pt"
    raw_state = torch.load(ckpt_path, weights_only=True)
    raw_state["frontend"]["fingerprint"] = "corrupted_or_outdated_frontend_hash"
    torch.save(raw_state, mismatched_ckpt)

    with pytest.raises(ValueError, match="Frontend fingerprint mismatch"):
        load_model(mismatched_ckpt, device="cpu", check_frontend=True)

    # 4. When check_frontend=False, it loads without raising
    unverified = load_model(mismatched_ckpt, device="cpu", check_frontend=False)
    assert unverified.config.speakers == ("F1", "M1", "F2", "F3")


def test_train_cli_main(tmp_path, monkeypatch):
    import json
    import sys
    from tiny_voca_zh.text import phonemize
    from tiny_voca_zh.train import main as train_main
    from tiny_voca_zh.infer import load_model, speak

    feats_dir = tmp_path / "features"
    feats_dir.mkdir()
    cfg = Config()

    frames = 8
    feat_data = {
        "wave": torch.zeros(frames * cfg.hop),
        "mel": torch.zeros(frames, cfg.n_mels),
        "prosody": torch.zeros(frames, 3),
    }
    torch.save(feat_data, feats_dir / "f0.pt")
    torch.save(feat_data, feats_dir / "f1.pt")

    p = phonemize("测试训练命令行。")
    row0 = {
        "path": str(feats_dir / "f0.pt"),
        "tokens": list(p.ids),
        "stress": list(p.stress),
        "durations": [frames // len(p.ids)] * len(p.ids),
        "frames": frames,
        "speaker": "F2",
    }
    row0["durations"][-1] += frames - sum(row0["durations"])
    row1 = dict(row0, path=str(feats_dir / "f1.pt"), speaker="F3")

    train_jsonl = tmp_path / "train.jsonl"
    with train_jsonl.open("w", encoding="utf-8") as f:
        f.write(json.dumps(row0) + "\n")
        f.write(json.dumps(row1) + "\n")

    val_jsonl = tmp_path / "val.jsonl"
    with val_jsonl.open("w", encoding="utf-8") as f:
        f.write(json.dumps(row0) + "\n")

    run_out = tmp_path / "run_cli"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tiny-voca-zh-train",
            "--train", str(train_jsonl),
            "--validation", str(val_jsonl),
            "--output", str(run_out),
            "--steps", "1",
            "--log-every", "1",
            "--save-every", "1",
            "--eval-every", "1",
            "--device", "cpu",
            "--seed", "42",
        ],
    )
    train_main()

    # 1. Output files exist
    assert (run_out / "train_log.jsonl").exists()
    assert (run_out / "val_log.jsonl").exists()
    assert (run_out / "checkpoint_000001.pt").exists()
    assert (run_out / "checkpoint_latest.pt").exists()
    assert (run_out / "checkpoint_best.pt").exists()

    # 2. Log contents structure
    t_log = [json.loads(line) for line in (run_out / "train_log.jsonl").read_text().splitlines() if line.strip()]
    assert len(t_log) == 1
    assert t_log[0]["step"] == 1
    assert "base_loss" in t_log[0] and "mel" in t_log[0] and "stft" in t_log[0]

    v_log = [json.loads(line) for line in (run_out / "val_log.jsonl").read_text().splitlines() if line.strip()]
    assert len(v_log) == 1
    assert v_log[0]["step"] == 1

    # 3. Model checkpoint loads and synthesizes
    loaded_model = load_model(run_out / "checkpoint_000001.pt", device="cpu", check_frontend=False)
    assert "F3" in loaded_model.config.speakers
    assert "F3" in getattr(loaded_model, "trained_speakers", ())
    assert (run_out / "training_state.pt").exists()
    wave_out, _, _ = speak(loaded_model, "训练产出物推理测试。", voice="F2")
    assert len(wave_out) > 0 and torch.isfinite(wave_out).all()
    # 4. Resume checkpoint with custom 4-speaker config (F1, M1, F2, F3) on F1-only fine-tune subset
    custom_ckpt = tmp_path / "custom_4spk.pt"
    from tiny_voca_zh.train import export_model
    m4 = TinyVocaZh(Config(speakers=("F1", "M1", "F2", "F3")))
    export_model(m4, custom_ckpt, step=5)
    f1_row = dict(row0, speaker="F1")
    f1_jsonl = tmp_path / "train_f1.jsonl"
    f1_jsonl.write_text(json.dumps(f1_row) + "\n", encoding="utf-8")
    resume_out = tmp_path / "run_resume"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tiny-voca-zh-train",
            "--train", str(f1_jsonl),
            "--output", str(resume_out),
            "--resume", str(custom_ckpt),
            "--fine-tune",
            "--steps", "1",
            "--log-every", "1",
            "--save-every", "1",
            "--device", "cpu",
            "--seed", "42",
        ],
    )
    train_main()
    resumed_model = load_model(resume_out / "checkpoint_000001.pt", device="cpu", check_frontend=False)
    assert resumed_model.config.speakers == ("F1", "M1", "F2", "F3")
    assert set(getattr(resumed_model, "trained_speakers", ())) == {"F1", "M1", "F2", "F3"}

def test_model_dsp_and_transformer_primitives():
    from tiny_voca_zh.model import (
        cepstrum_response, filtered, rotary_table, rotate, length_mask
    )

    # 1. cepstrum_response with all zeros produces flat unit gain 1.0 and zero phase
    fft = 512
    causal = torch.zeros(1, 10, 80)
    resp = cepstrum_response(causal, None, fft)
    assert resp.shape == (1, 10, fft // 2 + 1)
    assert torch.is_complex(resp)
    assert torch.allclose(resp.abs(), torch.ones_like(resp.abs()), atol=1e-5)
    assert torch.allclose(resp.angle(), torch.zeros_like(resp.angle()), atol=1e-5)

    # 2. cepstrum_response with anticausal liftering
    anti = torch.zeros(1, 10, 40)
    resp_anti = cepstrum_response(causal, anti, fft)
    assert resp_anti.shape == (1, 10, fft // 2 + 1)
    assert torch.is_complex(resp_anti)

    # 3. filtered frame mismatch raises ValueError
    hop = 128
    window = torch.hann_window(fft)
    source = torch.randn(1, 10 * hop)
    bad_resp = torch.ones(1, 5, fft // 2 + 1, dtype=torch.cfloat)
    with pytest.raises(ValueError, match="filter frames do not match the source"):
        filtered(source, bad_resp, fft, hop, window)

    # 4. RoPE rotate is an isometry (strictly preserves vector L2 norm)
    width = 32
    x = torch.randn(2, 8, width)
    table = rotary_table(8, width, x.device)
    rx = rotate(x, table)
    norm_orig = torch.norm(x, dim=-1)
    norm_rot = torch.norm(rx, dim=-1)
    assert torch.allclose(norm_orig, norm_rot, atol=1e-5), "Rotary embedding must preserve L2 norm"

    # 5. length_mask exact boolean mask construction
    lengths = torch.tensor([3, 5, 2])
    mask = length_mask(lengths, size=6)
    assert mask.shape == (3, 6)
    assert mask[0].tolist() == [True, True, True, False, False, False]
    assert mask[1].tolist() == [True, True, True, True, True, False]
    assert mask[2].tolist() == [True, True, False, False, False, False]

    # 6. Transformer Block, Stack, and Predictor masking invariants
    from tiny_voca_zh.model import Attention, Block, Stack, Predictor
    cfg = Config()
    t_len = 8
    b_lens = torch.tensor([5, 8])
    b_mask = length_mask(b_lens, size=t_len)
    b_table = rotary_table(t_len, cfg.channels // cfg.heads, b_mask.device)

    # Attention padding masking
    attn = Attention(cfg.channels, cfg.heads, dropout=0.0).eval()
    feat_in = torch.randn(2, t_len, cfg.channels, requires_grad=True)
    out_attn = attn(feat_in, b_mask, b_table)
    assert out_attn.shape == (2, t_len, cfg.channels)

    # Block residual masking
    blk = Block(cfg).eval()
    out_blk = blk(feat_in, b_mask, b_table)
    assert out_blk.shape == (2, t_len, cfg.channels)
    assert (out_blk[0, 5:] == 0.0).all(), "Padding steps in Block must be identically zero"

    # Stack multi-layer masking
    stack = Stack(cfg, layers=2).eval()
    out_stack = stack(feat_in, b_mask)
    assert out_stack.shape == (2, t_len, cfg.channels)
    assert (out_stack[0, 5:] == 0.0).all(), "Padding steps in Stack must be identically zero"

    # Predictor padding masking and gradient isolation
    pred = Predictor(cfg, outputs=1).eval()
    out_pred = pred(feat_in, b_mask)
    assert out_pred.shape == (2, t_len, 1)
    assert (out_pred[0, 5:] == 0.0).all(), "Padding steps in Predictor must be identically zero"

    loss_valid = out_pred[0, :5].sum() + out_pred[1].sum()
    loss_valid.backward()
    assert (feat_in.grad[0, 5:] == 0.0).all(), "Padding steps must receive zero gradient"
def test_source_filter_voicing_gate_and_crest_factor_reduction():
    from tiny_voca_zh.model import pulse_train, smooth_voiced_gate, SourceFilter

    # 1. smooth_voiced_gate interpolation and bounds
    v = torch.tensor([[0.0, 0.5, 1.0]])
    gate = smooth_voiced_gate(v, hop=4)
    assert gate.shape == (1, 12)
    assert (gate >= 0.0).all() and (gate <= 1.0).all()
    assert gate[0, 0].item() == 0.0
    assert gate[0, -1].item() == 1.0
    assert (gate[0, 1:] >= gate[0, :-1]).all(), "Monotonically increasing voicing gate"

    # 2. pulse_train Schroeder phase dispersion lowers crest factor by > 2x
    f0 = torch.tensor([[200.0, 250.0, 300.0]])
    p_schroeder = pulse_train(f0, sample_rate=24000, hop=256, schroeder=True)
    p_dirichlet = pulse_train(f0, sample_rate=24000, hop=256, schroeder=False)
    assert p_schroeder.shape == (1, 3 * 256)
    assert p_dirichlet.shape == (1, 3 * 256)
    assert torch.isfinite(p_schroeder).all()
    assert torch.isfinite(p_dirichlet).all()

    cf_schroeder = p_schroeder.abs().max() / torch.sqrt(torch.mean(p_schroeder ** 2))
    cf_dirichlet = p_dirichlet.abs().max() / torch.sqrt(torch.mean(p_dirichlet ** 2))
    assert cf_schroeder < cf_dirichlet * 0.5, f"Schroeder ({cf_schroeder:.2f}) must be < 0.5 * Dirichlet ({cf_dirichlet:.2f})"

    # 3. SourceFilter synthesis with voicing gate and padding zeroing
    cfg = Config()
    sf = SourceFilter(cfg).eval()
    hidden = torch.randn(1, 4, cfg.channels)
    f0_4 = torch.tensor([[220.0, 230.0, 240.0, 250.0]])
    lengths_4 = torch.tensor([4])
    voiced_4 = torch.tensor([[1.0, 1.0, 0.0, 0.0]])

    w_base = sf(hidden, f0_4, lengths_4, voiced=voiced_4, timbre_tilt=0.0)
    w_tilt = sf(hidden, f0_4, lengths_4, voiced=voiced_4, timbre_tilt=0.4)
    assert w_base.shape == (1, 4 * cfg.hop)
    assert w_tilt.shape == (1, 4 * cfg.hop)
    assert torch.isfinite(w_base).all()
    assert torch.isfinite(w_tilt).all()
    assert not torch.allclose(w_base, w_tilt)

    # Padding zeroing verification when length < frames
    lengths_half = torch.tensor([2])
    w_half = sf(hidden, f0_4, lengths_half)
    assert (w_half[:, 2 * cfg.hop:] == 0.0).all(), "Samples beyond lengths * hop must be identically 0"


def test_model_expand_hard_prosody_and_frequency_clamping():
    from tiny_voca_zh.model import TinyVocaZh, UtteranceTooLong

    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    model = TinyVocaZh(cfg).eval()

    # 1. Frequency calculation and bounds clamping
    log_f0_zero = torch.tensor([0.0])
    assert abs(model.frequency(log_f0_zero).item() - cfg.pitch_reference_hz) < 1e-4

    log_f0_extreme_low = torch.tensor([-10.0])
    assert abs(model.frequency(log_f0_extreme_low).item() - cfg.f0_min) < 1e-4

    log_f0_extreme_high = torch.tensor([10.0])
    assert abs(model.frequency(log_f0_extreme_high).item() - cfg.f0_max) < 1e-4

    # 2. Hard prosody bounds clamping (log_f0 in [-2.0, 1.5], voiced in {0, 1}, energy in [-4.5, 3.0])
    pred = torch.tensor([[[-10.0, 2.5, -10.0], [10.0, -2.5, 10.0]]])
    hard = TinyVocaZh.hard_prosody(pred)
    assert hard[0, 0, 0].item() == -2.0
    assert hard[0, 0, 1].item() == 1.0
    assert hard[0, 0, 2].item() == -4.5
    assert hard[0, 1, 0].item() == 1.5
    assert hard[0, 1, 1].item() == 0.0
    assert hard[0, 1, 2].item() == 3.0

    # 3. UtteranceTooLong exception when duration exceeds max_frames
    token_mask = torch.ones(1, 2, dtype=torch.bool)
    huge_durs = torch.tensor([[cfg.max_frames, 1]])
    hidden = torch.randn(1, 2, cfg.channels)
    speakers = torch.tensor([0])
    with pytest.raises(UtteranceTooLong, match="utterance exceeds max_frames"):
        model.expand(hidden, huge_durs, token_mask, speakers)

    # 4. Expansion 3D frame relative position and masking integrity
    normal_durs = torch.tensor([[3, 2]])
    exp_h, exp_mask, exp_lens = model.expand(hidden, normal_durs, token_mask, speakers)
    assert exp_h.shape == (1, 5, cfg.channels)
    assert exp_lens.item() == 5
    assert exp_mask.sum().item() == 5
    assert torch.isfinite(exp_h).all()
def test_model_widen_pitch_wobble_pause_gate_and_bounds():
    import math
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.model import TinyVocaZh

    cfg = Config()
    model = TinyVocaZh(cfg).eval()

    # 1. widen_pitch properties (identity, mean-preserving variance scaling)
    b, t = 2, 10
    prosody = torch.zeros(b, t, 3)
    prosody[:, :, 0] = torch.tensor([[-0.5, -0.3, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                                     [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]])
    prosody[:, :, 1] = 1.0  # all voiced
    frame_mask = torch.ones(b, t, dtype=torch.bool)

    # Identity at pitch_range = 1.0
    p_1 = TinyVocaZh.widen_pitch(prosody, frame_mask, 1.0)
    assert torch.allclose(p_1, prosody)

    # Flatten at pitch_range = 0.0
    p_0 = TinyVocaZh.widen_pitch(prosody, frame_mask, 0.0)
    mean_0 = prosody[0, :, 0].mean()
    assert torch.allclose(p_0[0, :, 0], torch.full((t,), mean_0), atol=1e-5)

    # Mean preservation and variance expansion with F3 pitch_range=1.20
    p_f3 = TinyVocaZh.widen_pitch(prosody, frame_mask, 1.20)
    assert torch.allclose(p_f3[0, :, 0].mean(), prosody[0, :, 0].mean(), atol=1e-5)
    assert p_f3[0, :, 0].std() > prosody[0, :, 0].std()

    # Variance compression with F2 pitch_range=0.95
    p_f2 = TinyVocaZh.widen_pitch(prosody, frame_mask, 0.95)
    assert torch.allclose(p_f2[0, :, 0].mean(), prosody[0, :, 0].mean(), atol=1e-5)
    assert p_f2[0, :, 0].std() < prosody[0, :, 0].std()

    # 2. pitch_wobble reproducibility and zero semitones
    wobble_0 = TinyVocaZh.pitch_wobble((b, t), semitones=0.0, seed=42, device=torch.device("cpu"))
    assert (wobble_0 == 0.0).all()

    wobble_a = TinyVocaZh.pitch_wobble((b, t), semitones=0.5, seed=42, device=torch.device("cpu"))
    wobble_b = TinyVocaZh.pitch_wobble((b, t), semitones=0.5, seed=42, device=torch.device("cpu"))
    assert torch.allclose(wobble_a, wobble_b)

    # 3. pause_gate smoothed window bounds in [0, 1]
    phone_ones = torch.ones(1, 10, dtype=torch.bool)
    gate_ones = model.pause_gate(phone_ones, torch.float32)
    assert gate_ones.shape == (1, 10 * cfg.hop)
    assert torch.allclose(gate_ones, torch.ones_like(gate_ones))

    phone_zeros = torch.zeros(1, 10, dtype=torch.bool)
    gate_zeros = model.pause_gate(phone_zeros, torch.float32)
    assert torch.allclose(gate_zeros, torch.zeros_like(gate_zeros))

    # 4. synthesize parameter range validation guards
    tokens = torch.tensor([[1, 5, 2]])
    stress = torch.tensor([[0, 1, 0]])
    lengths = torch.tensor([3])
    speakers = torch.tensor([0])

    with pytest.raises(ValueError, match="speed must be between 0.25 and 4"):
        model.synthesize(tokens, stress, lengths, speakers, speed=0.1)

    with pytest.raises(ValueError, match="pitch_range between 0 and 3"):
        model.synthesize(tokens, stress, lengths, speakers, pitch_range=4.0)

    with pytest.raises(ValueError, match="pitch_shift finite"):
        model.synthesize(tokens, stress, lengths, speakers, pitch_shift=float("nan"))


def test_model_expand_invariants_and_rope_relative_shift():
    import pytest
    import torch
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.model import TinyVocaZh, rotary_table, rotate

    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    model = TinyVocaZh(cfg).eval()

    # 1. model.expand invalid duration guard rails
    hidden = torch.randn(1, 2, cfg.channels)
    speakers = torch.tensor([0])

    # Negative duration
    token_mask = torch.ones(1, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match="invalid durations"):
        model.expand(hidden, torch.tensor([[3, -1]]), token_mask, speakers)

    # Non-zero duration on masked padding position
    mask_with_pad = torch.tensor([[True, False]])
    with pytest.raises(ValueError, match="invalid durations"):
        model.expand(hidden, torch.tensor([[3, 2]]), mask_with_pad, speakers)

    # Zero total frames
    with pytest.raises(ValueError, match="utterance has no frames"):
        model.expand(hidden, torch.tensor([[0, 0]]), token_mask, speakers)

    # Mismatched duration shape
    with pytest.raises(ValueError, match="invalid durations"):
        model.expand(hidden, torch.tensor([[3, 2, 1]]), token_mask, speakers)

    # 2. RoPE position 0 identity and relative shift dot-product invariance
    t_len, width = 8, 32
    x = torch.randn(2, t_len, width)
    table = rotary_table(t_len, width, x.device)
    rx = rotate(x, table)

    # Position 0 must be an exact identity (angle = 0, cos=1, sin=0)
    assert torch.allclose(rx[:, 0, :], x[:, 0, :], atol=1e-6)

    # Dot product between rotated vectors depends only on relative shift (m - n)
    q_const = torch.randn(1, 1, 1, width).expand(1, 1, t_len, width)
    k_const = torch.randn(1, 1, 1, width).expand(1, 1, t_len, width)
    q_rot = rotate(q_const, table)
    k_rot = rotate(k_const, table)

    dot_1_0 = (q_rot[0, 0, 1] * k_rot[0, 0, 0]).sum()
    dot_3_2 = (q_rot[0, 0, 3] * k_rot[0, 0, 2]).sum()
    dot_5_4 = (q_rot[0, 0, 5] * k_rot[0, 0, 4]).sum()
    dot_7_6 = (q_rot[0, 0, 7] * k_rot[0, 0, 6]).sum()

    assert torch.allclose(dot_1_0, dot_3_2, atol=1e-5)
    assert torch.allclose(dot_1_0, dot_5_4, atol=1e-5)
    assert torch.allclose(dot_1_0, dot_7_6, atol=1e-5)


def test_model_synthesize_batching_voiced_priors_and_guards():
    import pytest
    import torch
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.model import TinyVocaZh
    from tiny_voca_zh.text import phonemize

    cfg = Config(speakers=("F1", "M1", "F2", "F3"), max_tokens=64)
    model = TinyVocaZh(cfg).eval()

    # 1. model.encode argument validation guards
    good_tokens = torch.tensor([[1, 5, 2]])
    good_stress = torch.tensor([[0, 1, 0]])
    good_lens = torch.tensor([3])
    good_spk = torch.tensor([0])

    with pytest.raises(ValueError, match="expected tokens"):
        model.encode(good_tokens[0], good_stress, good_lens, good_spk)
    with pytest.raises(ValueError, match="expected tokens"):
        model.encode(good_tokens, good_stress[0], good_lens, good_spk)
    with pytest.raises(ValueError, match="expected tokens"):
        model.encode(good_tokens, good_stress, torch.tensor([[3]]), good_spk)
    with pytest.raises(ValueError, match="invalid token length"):
        model.encode(good_tokens, good_stress, torch.tensor([0]), good_spk)
    with pytest.raises(ValueError, match="invalid token length"):
        model.encode(good_tokens, good_stress, torch.tensor([4]), good_spk)

    # 2. Batch synthesis with unequal utterance lengths (B=2)
    p1 = phonemize("你好！")
    p2 = phonemize("今天天气真好，我们一起出去走走吧！")
    b_tokens = torch.nn.utils.rnn.pad_sequence([torch.tensor(p1.ids), torch.tensor(p2.ids)], batch_first=True)
    b_stress = torch.nn.utils.rnn.pad_sequence([torch.tensor(p1.stress), torch.tensor(p2.stress)], batch_first=True)
    b_lens = torch.tensor([len(p1), len(p2)])
    b_spk = torch.tensor([0, 1])

    wave, sample_lens, details = model.synthesize(b_tokens, b_stress, b_lens, b_spk, seed=42)
    assert wave.shape[0] == 2
    assert (sample_lens == details["durations"].sum(1) * cfg.hop).all()
    assert torch.isfinite(wave).all()

    # Verify zero-padding beyond sample_lens for shorter sequence
    assert sample_lens[0] < wave.shape[1]
    assert (wave[0, sample_lens[0]:] == 0.0).all(), "Padding steps in batch waveform must be exactly zero"

    # 3. Voiced prior knowledge injection on vowels and unvoiced consonants
    _, _, d_vv = model.synthesize(b_tokens, b_stress, b_lens, b_spk, voiced_vowels=True, seed=42)
    _, _, d_no_vv = model.synthesize(b_tokens, b_stress, b_lens, b_spk, voiced_vowels=False, seed=42)

    # In d_vv, vowel logits are clamped >= 2.0 and unvoiced <= -2.0
    assert d_vv["prosody"][..., 1].max().item() >= 2.0
    assert d_vv["prosody"][..., 1].min().item() <= -2.0
    # In d_no_vv, random model logits are unclamped
    assert not torch.allclose(d_vv["prosody"], d_no_vv["prosody"])

    # 4. Punctuation duration clamping via max_punct_frames
    _, _, d_p2 = model.synthesize(b_tokens, b_stress, b_lens, b_spk, max_punct_frames=2, seed=42)
    punct_mask = model.punct_tokens[b_tokens]
    punct_durs = d_p2["durations"][punct_mask]
    assert (punct_durs <= 2).all(), f"All punctuation durations must be <= 2 frames, got {punct_durs}"

    # 5. Pitch jitter determinism and acoustic impact
    w_j0, _, d_j0 = model.synthesize(b_tokens, b_stress, b_lens, b_spk, pitch_jitter=0.0, seed=123)
    w_j1, _, d_j1 = model.synthesize(b_tokens, b_stress, b_lens, b_spk, pitch_jitter=0.7, seed=123)
    w_j1_rep, _, d_j1_rep = model.synthesize(b_tokens, b_stress, b_lens, b_spk, pitch_jitter=0.7, seed=123)

    assert not torch.allclose(d_j0["pitch"], d_j1["pitch"])
    assert torch.equal(d_j1["pitch"], d_j1_rep["pitch"])
    assert torch.equal(w_j1, w_j1_rep)


def test_pulse_train_harmonic_pruning_and_source_filter_gradients():
    from tiny_voca_zh.model import SourceFilter, pulse_train

    # 1. Extreme F0 bounds (below min_f0 saturation and above cutoff pruning)
    for hz in (50.0, 285.0, 6000.0):
        f0 = torch.full((1, 4), hz)
        wave = pulse_train(f0, sample_rate=24000, hop=256, limit=0.22, max_harmonics=64, schroeder=True)
        assert wave.shape == (1, 4 * 256)
        assert wave.dtype == torch.float32
        assert torch.isfinite(wave).all()

    # 2. SourceFilter forward/backward autograd safety across timbre_tilt and unequal batch lengths
    cfg = Config()
    sf = SourceFilter(cfg)
    for tilt in (0.0, 0.35, -0.52):
        hidden = torch.randn(2, 6, cfg.channels, requires_grad=True)
        f0_b = torch.full((2, 6), 210.0)
        lengths_b = torch.tensor([6, 4])
        voiced_b = torch.ones(2, 6)
        wave = sf(hidden, f0_b, lengths_b, voiced=voiced_b, timbre_tilt=tilt)
        assert wave.shape == (2, 6 * cfg.hop)
        assert (wave[1, 4 * cfg.hop:] == 0.0).all()
        wave.pow(2).mean().backward()
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
