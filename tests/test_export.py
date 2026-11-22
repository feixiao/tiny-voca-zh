import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch

from tiny_voca_zh.config import Config
from tiny_voca_zh.export import export, metadata
from tiny_voca_zh.model import TinyVocaZh
from tiny_voca_zh.text import phonemize


def test_onnx_export_and_runtime(tmp_path):
    cfg = Config()
    model = TinyVocaZh(cfg).eval()
    onnx_path = tmp_path / "model.onnx"
    export(model, onnx_path)
    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 1_000_000  # ~21MB

    meta = metadata(model)
    assert meta["sample_rate"] == 24000
    assert len(meta["symbols"]) == 80
    assert "F2" in meta["voices"]
    assert "F1" in meta["available_voices"]
    assert "M1" in meta["available_voices"]
    assert "F2" in meta["available_voices"]
    assert "F3" in meta["available_voices"]
    assert "F2" in meta["voice_profiles"]
    assert "F3" in meta["voice_profiles"]
    assert meta["voice_samples"]["F1"] > 0

    # Verify with onnxruntime
    session = ort.InferenceSession(str(onnx_path))
    p = phonemize("你好，ONNX推理测试！")

    tokens = np.array([p.ids], dtype=np.int64)
    stress = np.array([p.stress], dtype=np.int64)
    voice = np.array([0], dtype=np.int64)
    speed = np.array([1.0], dtype=np.float32)
    pitch_shift = np.array([0.0], dtype=np.float32)
    pitch_range = np.array([1.0], dtype=np.float32)

    outputs = session.run(None, {
        "tokens": tokens,
        "stress": stress,
        "voice": voice,
        "speed": speed,
        "pitch_shift": pitch_shift,
        "pitch_range": pitch_range,
    })
    audio, durations = outputs

    assert audio.ndim == 2
    assert audio.shape[0] == 1
    assert audio.shape[1] > 0
    assert np.isfinite(audio).all()
    assert durations.shape == tokens.shape

    # Verify F2 (御姐) and F3 (少女) profiles through ONNX runtime
    outputs_f2 = session.run(None, {
        "tokens": tokens,
        "stress": stress,
        "voice": voice,
        "speed": np.array([meta["voice_profiles"]["F2"]["speed"]], dtype=np.float32),
        "pitch_shift": np.array([meta["voice_profiles"]["F2"]["pitch_shift"]], dtype=np.float32),
        "pitch_range": np.array([meta["voice_profiles"]["F2"]["pitch_range"]], dtype=np.float32),
    })
    audio_f2, durations_f2 = outputs_f2
    assert audio_f2.shape[0] == 1 and np.isfinite(audio_f2).all()

    outputs_f3 = session.run(None, {
        "tokens": tokens,
        "stress": stress,
        "voice": voice,
        "speed": np.array([meta["voice_profiles"]["F3"]["speed"]], dtype=np.float32),
        "pitch_shift": np.array([meta["voice_profiles"]["F3"]["pitch_shift"]], dtype=np.float32),
        "pitch_range": np.array([meta["voice_profiles"]["F3"]["pitch_range"]], dtype=np.float32),
    })
    audio_f3, durations_f3 = outputs_f3
    assert audio_f3.shape[0] == 1 and np.isfinite(audio_f3).all()

def test_export_cli_main(tmp_path, monkeypatch):
    from tiny_voca_zh.export import main
    out_onnx = tmp_path / "cli_model.onnx"
    monkeypatch.setattr("sys.argv", ["tiny-voca-zh-export", "--output", str(out_onnx)])
    main()
    assert out_onnx.exists() and out_onnx.stat().st_size > 1_000_000
    meta_json = out_onnx.with_suffix(".json")
    assert meta_json.exists()
    meta_data = json.loads(meta_json.read_text(encoding="utf-8"))
    assert set(meta_data["available_voices"]) == {"F1", "M1", "F2", "F3"}
    assert set(meta_data["voice_profiles"].keys()) == {"F1", "M1", "F2", "F3"}
    for spk in ("F1", "M1", "F2", "F3"):
        prof = meta_data["voice_profiles"][spk]
        assert "name" in prof
        assert "speed" in prof
        assert "pitch_shift" in prof
        assert "pitch_range" in prof
        assert "timbre_tilt" in prof
        assert "speaker_slot" in prof

def test_onnx_runtime_trained_model_f2_f3_pitch_separation(tmp_path):
    import librosa
    import pytest
    from tiny_voca_zh.infer import DEFAULT_WEIGHTS, load_model
    if not DEFAULT_WEIGHTS.exists():
        pytest.skip("Default weights not available")

    model = load_model(DEFAULT_WEIGHTS, "cpu", check_frontend=False)
    onnx_path = tmp_path / "trained_model.onnx"
    export(model, onnx_path)
    meta = metadata(model)
    session = ort.InferenceSession(str(onnx_path))

    p = phonemize("你好，欢迎使用汉语超轻量级语音合成系统。")
    tokens = np.array([p.ids], dtype=np.int64)
    stress = np.array([p.stress], dtype=np.int64)
    voice = np.array([0], dtype=np.int64)

    out_f2, _ = session.run(None, {
        "tokens": tokens,
        "stress": stress,
        "voice": voice,
        "speed": np.array([meta["voice_profiles"]["F2"]["speed"]], dtype=np.float32),
        "pitch_shift": np.array([meta["voice_profiles"]["F2"]["pitch_shift"]], dtype=np.float32),
        "pitch_range": np.array([meta["voice_profiles"]["F2"]["pitch_range"]], dtype=np.float32),
    })

    out_f3, _ = session.run(None, {
        "tokens": tokens,
        "stress": stress,
        "voice": voice,
        "speed": np.array([meta["voice_profiles"]["F3"]["speed"]], dtype=np.float32),
        "pitch_shift": np.array([meta["voice_profiles"]["F3"]["pitch_shift"]], dtype=np.float32),
        "pitch_range": np.array([meta["voice_profiles"]["F3"]["pitch_range"]], dtype=np.float32),
    })

    f0_2, _, _ = librosa.pyin(out_f2[0], fmin=100, fmax=500, sr=24000)
    f0_3, _, _ = librosa.pyin(out_f3[0], fmin=100, fmax=500, sr=24000)
    med_2 = float(np.nanmedian(f0_2))
    med_3 = float(np.nanmedian(f0_3))
    assert 160.0 <= med_2 <= 210.0, f"Expected F2 ~185Hz, got {med_2:.1f}Hz"
    assert 250.0 <= med_3 <= 320.0, f"Expected F3 ~285Hz, got {med_3:.1f}Hz"
    assert med_3 > med_2 * 1.35, f"Expected F3 ({med_3:.1f}Hz) > 1.35 * F2 ({med_2:.1f}Hz)"
def test_onnx_runtime_all_four_voices_synthesis(tmp_path):
    import pytest
    from tiny_voca_zh.infer import DEFAULT_WEIGHTS, load_model
    if not DEFAULT_WEIGHTS.exists():
        pytest.skip("Default weights not available")

    model = load_model(DEFAULT_WEIGHTS, "cpu", check_frontend=False)
    onnx_path = tmp_path / "model_4spk.onnx"
    export(model, onnx_path)
    meta = metadata(model)
    session = ort.InferenceSession(str(onnx_path))

    p = phonemize("你好，欢迎使用汉语超轻量级语音合成系统。")
    tokens = np.array([p.ids], dtype=np.int64)
    stress = np.array([p.stress], dtype=np.int64)

    for spk in ("F1", "M1", "F2", "F3"):
        prof = meta["voice_profiles"][spk]
        voice_idx = 1 if prof["speaker_slot"] == "M1" else 0
        audio, durs = session.run(None, {
            "tokens": tokens,
            "stress": stress,
            "voice": np.array([voice_idx], dtype=np.int64),
            "speed": np.array([prof["speed"]], dtype=np.float32),
            "pitch_shift": np.array([prof["pitch_shift"]], dtype=np.float32),
            "pitch_range": np.array([prof["pitch_range"]], dtype=np.float32),
        })
        assert audio.ndim == 2 and audio.shape[0] == 1 and audio.shape[1] > 0
        assert np.isfinite(audio).all()
        assert durs.shape == tokens.shape and np.all(durs >= 1)
def test_onnx_runtime_multi_clause_and_duration_scaling(tmp_path):
    import pytest
    from tiny_voca_zh.infer import DEFAULT_WEIGHTS, load_model
    from tiny_voca_zh.text import SYMBOL_TO_ID
    if not DEFAULT_WEIGHTS.exists():
        pytest.skip("Default weights not available")

    model = load_model(DEFAULT_WEIGHTS, "cpu", check_frontend=False)
    onnx_path = tmp_path / "model_multi_clause.onnx"
    export(model, onnx_path)
    meta = metadata(model)
    session = ort.InferenceSession(str(onnx_path))

    text = "职场如战场，决策需要理智与远见；保持沉稳，才是取胜之道！"
    p = phonemize(text)
    tokens = np.array([p.ids], dtype=np.int64)
    stress = np.array([p.stress], dtype=np.int64)

    punct_ids = {SYMBOL_TO_ID[s] for s in (",", ";", "!", "。", "；", "！") if s in SYMBOL_TO_ID}
    punct_mask = np.isin(tokens[0], list(punct_ids))

    dur_sums = {}
    for spk in ("F1", "M1", "F2", "F3"):
        prof = meta["voice_profiles"][spk]
        voice_idx = 1 if prof["speaker_slot"] == "M1" else 0
        audio, durs = session.run(None, {
            "tokens": tokens,
            "stress": stress,
            "voice": np.array([voice_idx], dtype=np.int64),
            "speed": np.array([prof["speed"]], dtype=np.float32),
            "pitch_shift": np.array([prof["pitch_shift"]], dtype=np.float32),
            "pitch_range": np.array([prof["pitch_range"]], dtype=np.float32),
        })
        assert audio.ndim == 2 and audio.shape[0] == 1
        assert np.isfinite(audio).all()
        # Conservation of frames to samples
        assert audio.shape[1] == durs.sum() * model.config.hop
        # Punctuation frames obey clamping
        if punct_mask.any():
            assert (durs[0, punct_mask] <= 80).all()
        dur_sums[spk] = int(durs.sum())

    # F3 (Mia, speed 1.03) speaks faster with fewer frames than F2 (Vivian, speed 0.985)
    assert dur_sums["F3"] < dur_sums["F2"], f"Expected F3 ({dur_sums['F3']}) < F2 ({dur_sums['F2']})"

def test_web_worker_alias_and_profile_synchronization():
    from tiny_voca_zh.infer import VOICE_PROFILES, VOICE_ALIASES
    worker_path = Path(__file__).resolve().parent.parent / "web" / "public" / "worker.js"
    assert worker_path.exists(), "web/public/worker.js must exist"
    content = worker_path.read_text(encoding="utf-8")

    for alias in ("F1", "SERENA", "标准女声", "M1", "UNCLE_FU", "标准男声", "F2", "YUJIE", "VIVIAN", "御姐", "御姐音", "F3", "SHAONV", "MIA", "少女", "少女音"):
        assert f'"{alias}"' in content or f"'{alias}'" in content, f"Missing alias {alias} in worker.js"

    for spk in ("F1", "M1", "F2", "F3"):
        prof = VOICE_PROFILES[spk]
        ps_str = f"{prof['pitch_shift']:.4f}"
        assert ps_str in content, f"Pitch shift {ps_str} for {spk} must be in worker.js"

def test_multi_platform_config_profile_synchronization():
    import json
    from tiny_voca_zh.infer import VOICE_PROFILES, AVAILABLE_VOICES
    root = Path(__file__).resolve().parent.parent
    config_files = [
        root / "weights" / "tiny-voca-zh.json",
        root / "web" / "public" / "assets" / "config.json",
        root / "android" / "app" / "src" / "main" / "assets" / "config.json",
    ]

    for cfg_path in config_files:
        assert cfg_path.exists(), f"Configuration file {cfg_path} must exist"
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert "available_voices" in data
        for spk in AVAILABLE_VOICES:
            assert spk in data["available_voices"], f"{spk} missing from available_voices in {cfg_path}"
            assert spk in data["voice_profiles"], f"{spk} missing from voice_profiles in {cfg_path}"
            p_disk = data["voice_profiles"][spk]
            p_py = VOICE_PROFILES[spk]
            assert abs(p_disk["pitch_shift"] - p_py["pitch_shift"]) < 1e-4, f"Pitch shift mismatch for {spk} in {cfg_path}"
            assert abs(p_disk["speed"] - p_py["speed"]) < 1e-4, f"Speed mismatch for {spk} in {cfg_path}"
            assert abs(p_disk["pitch_range"] - p_py["pitch_range"]) < 1e-4, f"Pitch range mismatch for {spk} in {cfg_path}"
            assert abs(p_disk.get("timbre_tilt", 0.0) - p_py.get("timbre_tilt", 0.0)) < 1e-4, f"Timbre tilt mismatch for {spk} in {cfg_path}"
def test_android_engine_profile_and_alias_synchronization():
    from tiny_voca_zh.infer import VOICE_PROFILES
    kt_path = Path(__file__).resolve().parent.parent / "android" / "app" / "src" / "main" / "java" / "com" / "fx" / "tinyvocazh" / "engine" / "TtsEngine.kt"
    assert kt_path.exists(), f"Android TtsEngine.kt must exist at {kt_path}"
    content = kt_path.read_text(encoding="utf-8")

    # Verify all primary aliases
    for alias in ("F1", "SERENA", "标准女声", "M1", "UNCLE_FU", "标准男声", "F2", "YUJIE", "VIVIAN", "御姐", "御姐音", "F3", "SHAONV", "MIA", "少女", "少女音"):
        assert f'"{alias}"' in content or f'"{alias.upper()}"' in content or alias in content, f"Missing alias {alias} in TtsEngine.kt"

    # Verify acoustic parameter string parity
    for spk in ("F1", "M1", "F2", "F3"):
        prof = VOICE_PROFILES[spk]
        ps_str = f"{prof['pitch_shift']:.4f}f"
        assert ps_str in content, f"Pitch shift {ps_str} for {spk} must be in TtsEngine.kt"
        if "speed" in prof and prof["speed"] != 1.0:
            sp_str = f"{prof['speed']}f"
            assert sp_str in content, f"Speed scale {sp_str} for {spk} must be in TtsEngine.kt"
        if "pitch_range" in prof and prof["pitch_range"] != 1.0:
            pr_str = f"{prof['pitch_range']:.2f}f"
            assert pr_str in content, f"Pitch range {pr_str} for {spk} must be in TtsEngine.kt"
