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
    assert "F2" in meta_data["available_voices"]
    assert "F3" in meta_data["available_voices"]
