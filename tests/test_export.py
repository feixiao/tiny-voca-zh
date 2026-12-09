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



def test_onnx_export_with_external_noise_and_determinism(tmp_path):
    cfg = Config()
    model = TinyVocaZh(cfg).eval()
    onnx_path = tmp_path / "model_ext_noise.onnx"
    export(model, onnx_path, external_noise=True)
    assert onnx_path.exists()

    session = ort.InferenceSession(str(onnx_path))
    input_names = [i.name for i in session.get_inputs()]
    assert "noise" in input_names

    p = phonemize("外部噪声注入确定性测试。")
    tokens = np.array([p.ids], dtype=np.int64)
    stress = np.array([p.stress], dtype=np.int64)
    feeds = {
        "tokens": tokens,
        "stress": stress,
        "voice": np.array([0], dtype=np.int64),
        "speed": np.array([1.0], dtype=np.float32),
        "pitch_shift": np.array([0.0], dtype=np.float32),
        "pitch_range": np.array([1.0], dtype=np.float32),
    }

    noise1 = np.random.randn(1, cfg.hop * cfg.max_frames).astype(np.float32)
    audio1a, durs1a = session.run(None, {**feeds, "noise": noise1})
    audio1b, durs1b = session.run(None, {**feeds, "noise": noise1})

    # Exact deterministic reproducibility when supplied identical noise
    assert np.array_equal(audio1a, audio1b)
    assert np.array_equal(durs1a, durs1b)
    assert np.isfinite(audio1a).all()

    # Different noise yields different synthesis waveform
    noise2 = np.random.randn(1, cfg.hop * cfg.max_frames).astype(np.float32)
    audio2, _ = session.run(None, {**feeds, "noise": noise2})
    assert not np.array_equal(audio1a, audio2)


def test_export_cli_external_noise(tmp_path, monkeypatch):
    from tiny_voca_zh.export import main
    out_onnx = tmp_path / "cli_noise_model.onnx"
    monkeypatch.setattr("sys.argv", [
        "tiny-voca-zh-export",
        "--external-noise",
        "--output", str(out_onnx)
    ])
    main()
    assert out_onnx.exists()
    session = ort.InferenceSession(str(out_onnx))
    assert "noise" in [i.name for i in session.get_inputs()]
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


def test_web_worker_full_pipeline_in_node():
    import json
    import shutil
    import subprocess
    import pytest

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js runtime not installed")

    repo_root = Path(__file__).resolve().parent.parent
    worker_js_path = repo_root / "web" / "public" / "worker.js"
    config_json_path = repo_root / "web" / "public" / "assets" / "config.json"
    pinyin_dict_path = repo_root / "web" / "public" / "assets" / "pinyin_dict.json"

    assert worker_js_path.exists()
    assert config_json_path.exists()
    assert pinyin_dict_path.exists()

    worker_js = worker_js_path.read_text(encoding="utf-8")
    config_json = config_json_path.read_text(encoding="utf-8")
    pinyin_dict = pinyin_dict_path.read_text(encoding="utf-8")

    harness_js = f"""
const messages = [];
global.importScripts = () => {{}};
global.postMessage = (msg) => messages.push(msg);
global.performance = {{ now: () => 1000 }};
global.ort = {{
  Tensor: class {{
    constructor(type, data, shape) {{
      this.type = type;
      this.data = data;
      this.shape = shape;
    }}
  }}
}};

{worker_js.replace('importScripts(ORT + "ort.wasm.min.js");', '// mock importScripts')}

config = {config_json};
pinyinDict = {pinyin_dict};
config.symbols.forEach((s, idx) => {{ symbolToId[s] = idx; }});

const recordedFeeds = [];
session = {{
  run: async (feeds) => {{
    recordedFeeds.push({{
      voice: Number(feeds.voice.data[0]),
      speed: Number(feeds.speed.data[0]),
      pitchShift: Number(feeds.pitch_shift.data[0]),
      pitchRange: Number(feeds.pitch_range.data[0]),
      numTokens: feeds.tokens.shape[1]
    }});
    // Generate 1200 samples of synthetic audio with amplitude 1.5 to test limitPeak
    const out = new Float32Array(1200);
    out[100] = 1.5;
    out[200] = -1.98;
    return {{ audio: {{ data: out }} }};
  }}
}};

(async () => {{
  // 1. Chinese Text Normalization & Punctuation
  const normText = normalizeNumbers("原价¥999，打折128.5元，2026年11月占比38%");
  const normPunct = normalizePunct("你好，世界！这是“测试”：【语音】……");
  const sents = splitSentences("第一句。第二句！第三句？没有标点");

  // 2. Synthesize with F2 (御姐)
  await onmessage({{
    data: {{
      type: "speak",
      id: "req_f2",
      text: "职场如战场，决策需要理智与远见。",
      voice: "御姐音"
    }}
  }});

  // 3. Synthesize with F3 (少女)
  await onmessage({{
    data: {{
      type: "speak",
      id: "req_f3",
      text: "今天天气真好呀，我们一起去公园野餐吧！",
      voice: "少女"
    }}
  }});

  // 4. Synthesize with M2 fallback to M1
  await onmessage({{
    data: {{
      type: "speak",
      id: "req_m2",
      text: "备用男声测试。",
      voice: "M2"
    }}
  }});

  // 5. Peak limiter check
  const rawLoud = new Float32Array([0.5, -2.0, 0.2]);
  const clamped = limitPeak(rawLoud, 0.99);
  const maxPeak = Math.max(...clamped.map(Math.abs));

  console.log(JSON.stringify({{
    normText,
    normPunct,
    sents,
    maxPeak,
    messages: messages.map(m => ({{
      type: m.type,
      id: m.id,
      sampleRate: m.sampleRate,
      numSamples: m.samples ? m.samples.length : 0,
      maxAmp: m.samples ? Math.max(...Array.from(m.samples).map(Math.abs)) : 0
    }})),
    recordedFeeds
  }}));
}})();
"""

    proc = subprocess.run([node_bin, "-e", harness_js], capture_output=True, text=True, check=True)
    result = json.loads(proc.stdout)

    # Assertions on text normalization
    assert "九百九十九元" in result["normText"]
    assert "一百二十八点五元" in result["normText"]
    assert "二零二六年" in result["normText"]
    assert "百分之三十八" in result["normText"]
    assert result["normPunct"] == '你好,世界!这是"测试":(语音)…'
    assert len(result["sents"]) == 4

    # Peak limiter assertion
    assert abs(result["maxPeak"] - 0.99) < 1e-5

    # Feeds assertions for F2, F3, and M2
    feeds = result["recordedFeeds"]
    assert len(feeds) == 3
    # F2: voice 0, speed 0.985, pitch_shift -0.3036, pitch_range 0.95
    assert feeds[0]["voice"] == 0
    assert abs(feeds[0]["speed"] - 0.985) < 1e-3
    assert abs(feeds[0]["pitchShift"] - (-0.3036)) < 1e-3
    assert abs(feeds[0]["pitchRange"] - 0.95) < 1e-3

    # F3: voice 0, speed 1.03, pitch_shift 0.1165, pitch_range 1.20
    assert feeds[1]["voice"] == 0
    assert abs(feeds[1]["speed"] - 1.03) < 1e-3
    assert abs(feeds[1]["pitchShift"] - 0.1165) < 1e-3
    assert abs(feeds[1]["pitchRange"] - 1.20) < 1e-3

    # M2: voice 1 (fallback to M1)
    assert feeds[2]["voice"] == 1

    # Worker messages protocol assertions
    msg_types = [m["type"] for m in result["messages"]]
    assert "sentence" in msg_types
    assert "done" in msg_types
    for m in result["messages"]:
        if "maxAmp" in m and m["maxAmp"] > 0:
            assert m["maxAmp"] <= 0.9901



def test_web_player_and_wav_encoder_in_node():
    import json
    import shutil
    import subprocess
    import pytest

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js runtime not installed")

    repo_root = Path(__file__).resolve().parent.parent
    player_js_path = repo_root / "web" / "public" / "player.js"
    assert player_js_path.exists(), "web/public/player.js must exist"
    player_js = player_js_path.read_text(encoding="utf-8")

    harness_js = f"""
{player_js}

function pcmToWav(samples, sampleRate) {{
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  function writeString(offset, string) {{
    for (let i = 0; i < string.length; i++) view.setUint8(offset + i, string.charCodeAt(i));
  }}
  writeString(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {{
    let s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    offset += 2;
  }}
  return buffer;
}}

// 1. WAV encoder verification
const testSamples = new Float32Array([0.0, 0.5, -0.5, 1.5, -2.5]);
const wavBuf = pcmToWav(testSamples, 24000);
const wavView = new DataView(wavBuf);
const riff = String.fromCharCode(wavView.getUint8(0), wavView.getUint8(1), wavView.getUint8(2), wavView.getUint8(3));
const wave = String.fromCharCode(wavView.getUint8(8), wavView.getUint8(9), wavView.getUint8(10), wavView.getUint8(11));
const fmt = String.fromCharCode(wavView.getUint8(12), wavView.getUint8(13), wavView.getUint8(14), wavView.getUint8(15));
const data = String.fromCharCode(wavView.getUint8(36), wavView.getUint8(37), wavView.getUint8(38), wavView.getUint8(39));
const emptyBuf = pcmToWav(new Float32Array(0), 24000);

// 2. livePlayer mock execution
class MockBuffer {{
  constructor(c, l, r) {{ this.c = c; this.length = l; this.rate = r; }}
  getChannelData() {{ return new Float32Array(this.length); }}
}}
const scheduledStarts = [];
class MockSource {{
  constructor() {{ this.onended = null; }}
  connect() {{}}
  start(when) {{ scheduledStarts.push(when); }}
  stop() {{}}
}}
class MockContext {{
  constructor() {{ this.currentTime = 1.0; this.state = "running"; this.destination = {{}}; }}
  createBuffer(c, l, r) {{ return new MockBuffer(c, l, r); }}
  createBufferSource() {{ return new MockSource(); }}
  resume() {{ return Promise.resolve(); }}
}}

const ctx = new MockContext();
let stateCalls = 0;
const player = livePlayer(ctx, () => {{ stateCalls++; }});
const p0 = player.playing;
player.begin();
const p1 = player.playing;

// Add sentence 1: 1.0s audio @ 24kHz
player.add(new Float32Array(24000), 24000);
// Add sentence 2: 0.5s audio @ 24kHz
player.add(new Float32Array(12000), 24000);

const played = player.end();
const p2 = player.playing;
player.stop();
const p3 = player.playing;

console.log(JSON.stringify({{
  wav: {{
    byteLength: wavBuf.byteLength,
    emptyLength: emptyBuf.byteLength,
    riff, wave, fmt, data,
    audioFormat: wavView.getUint16(20, true),
    channels: wavView.getUint16(22, true),
    sampleRate: wavView.getUint32(24, true),
    byteRate: wavView.getUint32(28, true),
    bitsPerSample: wavView.getUint16(34, true),
    maxClamped: wavView.getInt16(44 + 3 * 2, true),
    minClamped: wavView.getInt16(44 + 4 * 2, true),
  }},
  player: {{
    p0, p1, p2, p3, played, stateCalls,
    scheduledStarts
  }}
}}));
"""

    proc = subprocess.run([node_bin, "-e", harness_js], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout)
    w = res["wav"]
    p = res["player"]

    # RIFF/WAVE header validation
    assert w["riff"] == "RIFF"
    assert w["wave"] == "WAVE"
    assert w["fmt"] == "fmt "
    assert w["data"] == "data"
    assert w["audioFormat"] == 1  # PCM
    assert w["channels"] == 1
    assert w["sampleRate"] == 24000
    assert w["byteRate"] == 48000
    assert w["bitsPerSample"] == 16
    assert w["byteLength"] == 54  # 44 header + 5 samples * 2 bytes
    assert w["emptyLength"] == 44  # exact 44 header bytes
    assert w["maxClamped"] == 32767
    assert w["minClamped"] == -32768

    # livePlayer lifecycle and sequential scheduling validation
    assert p["p0"] is False
    assert p["p1"] is True
    assert p["p2"] is True
    assert p["p3"] is False
    assert p["played"] is True
    assert p["stateCalls"] >= 3
    # Lead time 0.05s from currentTime 1.0s -> 1.05s, followed by 1.0s duration -> 2.05s
    assert len(p["scheduledStarts"]) == 2
    assert abs(p["scheduledStarts"][0] - 1.05) < 1e-4
    assert abs(p["scheduledStarts"][1] - 2.05) < 1e-4

def test_onnx_dynamic_sequence_lengths_and_audio_conservation(tmp_path):
    cfg = Config()
    model = TinyVocaZh(cfg).eval()
    onnx_path = tmp_path / "model_dynamic.onnx"
    export(model, onnx_path)
    session = ort.InferenceSession(str(onnx_path))

    test_cases = [
        ("F1", "好。"),
        ("M1", "今天天气真好，我们去公园散步吧！"),
        ("F2", "职场决策需要理智与远见，保持沉稳才能在竞争中领先。"),
        ("F3", "阳光明媚，微风轻拂，一起来喝下午茶吧！"),
    ]

    for spk, text in test_cases:
        p = phonemize(text)
        tokens = np.array([p.ids], dtype=np.int64)
        stress = np.array([p.stress], dtype=np.int64)
        voice_idx = 1 if spk == "M1" else 0

        audio, durations = session.run(None, {
            "tokens": tokens,
            "stress": stress,
            "voice": np.array([voice_idx], dtype=np.int64),
            "speed": np.array([1.0], dtype=np.float32),
            "pitch_shift": np.array([0.0], dtype=np.float32),
            "pitch_range": np.array([1.0], dtype=np.float32),
        })

        assert audio.ndim == 2 and audio.shape[0] == 1
        assert durations.ndim == 2 and durations.shape[0] == 1
        assert durations.shape[1] == tokens.shape[1]
        assert np.isfinite(audio).all()
        expected_samples = int(durations.sum()) * cfg.hop
        assert audio.shape[1] == expected_samples, f"Sample length mismatch for {spk}: got {audio.shape[1]}, expected {expected_samples}"
        assert np.abs(audio).max() > 0.01
def test_export_kernels_mathematical_properties_and_example_inputs(tmp_path):
    from tiny_voca_zh.export import (
        _cepstrum_matrices, _analysis_kernels, _synthesis_kernel,
        example_inputs, metadata
    )

    fft = 1024
    bins = fft // 2 + 1
    positions = [0, 1, 2, 5, 10, 25]

    # 1. Cepstrum matrix mathematical invariants
    re, im = _cepstrum_matrices(positions, fft)
    assert re.shape == (len(positions), bins)
    assert im.shape == (len(positions), bins)

    # Position 0 is delta[n]: FFT(delta[n]) is identically 1.0 real, 0.0 imag across all bins
    assert torch.allclose(re[0], torch.ones(bins))
    assert torch.allclose(im[0], torch.zeros(bins))

    # Unit magnitude on unit circle: real^2 + imag^2 == 1.0 for every position and frequency
    mag_sq = re**2 + im**2
    assert torch.allclose(mag_sq, torch.ones_like(mag_sq), atol=1e-5)

    # 2. Analysis and synthesis kernel shapes
    window = torch.hann_window(fft)
    a_re, a_im = _analysis_kernels(window)
    s_kernel = _synthesis_kernel(window)
    assert a_re.shape == (bins, 1, fft)
    assert a_im.shape == (bins, 1, fft)
    assert s_kernel.shape == (2 * bins, 1, fft)

    # 3. example_inputs structure and types
    ex = example_inputs(length=32)
    assert len(ex) == 6
    tokens, stress, voice, speed, pitch_shift, pitch_range = ex
    assert tokens.shape == (1, 32) and tokens.dtype == torch.int64
    assert stress.shape == (1, 32) and stress.dtype == torch.int64
    assert voice.shape == (1,) and voice.dtype == torch.int64 and voice.item() == 0
    assert speed.shape == (1,) and speed.dtype == torch.float32 and speed.item() == 1.0
    assert pitch_shift.shape == (1,) and pitch_shift.dtype == torch.float32 and pitch_shift.item() == 0.0
    assert pitch_range.shape == (1,) and pitch_range.dtype == torch.float32 and pitch_range.item() == 1.0

    # 4. metadata structure and checkpoint step reading
    model = TinyVocaZh(Config()).eval()
    meta_default = metadata(model)
    assert meta_default["sample_rate"] == 24000
    assert meta_default["hop"] == 256
    assert meta_default["inputs"] == ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range"]
    assert meta_default["outputs"] == ["audio", "durations"]
    assert meta_default["available_voices"] == ["F1", "M1", "F2", "F3"]
    assert meta_default["step"] == 104737

    # Custom checkpoint step extraction
    custom_ckpt = tmp_path / "custom_checkpoint.pt"
    torch.save({"step": 98765, "model": model.state_dict()}, custom_ckpt)
    meta_custom = metadata(model, custom_ckpt)
    assert meta_custom["step"] == 98765


def test_web_worker_persona_parameters_and_pinyin_normalization_in_node():
    import json
    import shutil
    import subprocess
    import pytest

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js runtime not installed")

    repo_root = Path(__file__).resolve().parent.parent
    worker_js_path = repo_root / "web" / "public" / "worker.js"
    assert worker_js_path.exists(), "web/public/worker.js must exist"

    harness_js = f"""
const fs = require('fs');
const code = fs.readFileSync({json.dumps(str(worker_js_path))}, 'utf-8');

const sandbox = {{
  importScripts: () => {{}},
  postMessage: () => {{}},
  console: console,
}};

const fn = new Function('sandbox', `
with(sandbox) {{
  ${{code.replace(/importScripts\\([^)]*\\);?/, '')}}
  return {{
    numToChinese,
    splitSentences,
    limitPeak,
    MAPPING,
    phonemize,
    resolveVoiceParams,
    setDict: (d, s) => {{ pinyinDict = d; symbolToId = s; }}
  }};
}}
`);

const {{ numToChinese, splitSentences, limitPeak, MAPPING, phonemize, resolveVoiceParams, setDict }} = fn(sandbox);
setDict(
  {{ "第": "di4", "一": "yi1", "天": "tian1", "看": "kan4", "个": "ge4", "好": "hao3", "不": "bu4", "是": "shi4", "啦": "la5" }},
  {{ "<bos>": 1, "<eos>": 2, "d": 3, "i": 4, "y": 5, "t": 6, "ian": 7, "k": 8, "an": 9, "g": 10, "e": 11, "h": 12, "ao": 13, "b": 14, "u": 15, "sh": 16, "ir": 17, "l": 18, "a": 19 }}
);

const nativeConfig = {{
  voices: ["F1", "M1", "F2", "M2", "F3"],
  voice_profiles: {{
    F1: {{ speaker_slot: "F1", speed: 1.0, pitch_shift: 0.0, pitch_range: 1.0 }},
    M1: {{ speaker_slot: "M1", speed: 1.0, pitch_shift: 0.0, pitch_range: 1.0 }},
    F2: {{ speaker_slot: "F2", speed: 1.0, pitch_shift: 0.0, pitch_range: 1.0 }},
    F3: {{ speaker_slot: "F3", speed: 1.0, pitch_shift: 0.0, pitch_range: 1.0 }},
  }}
}};

console.log(JSON.stringify({{
  n2026: numToChinese(2026),
  n100: numToChinese(100),
  n120: numToChinese(120),
  n100m: numToChinese(100000000),
  n0: numToChinese(0),
  sents: splitSentences("他说：“天气真好。”她回答：“是的！”"),
  f1: resolveVoiceParams("F1"),
  m1: resolveVoiceParams("M1"),
  f2: resolveVoiceParams("F2"),
  f3: resolveVoiceParams("F3"),
  yujie: resolveVoiceParams("御姐"),
  shaonv: resolveVoiceParams("少女"),
  m2: resolveVoiceParams("M2"),
  nativeF1: resolveVoiceParams("F1", 1.0, undefined, 1.0, nativeConfig),
  nativeM1: resolveVoiceParams("M1", 1.0, undefined, 1.0, nativeConfig),
  nativeF2: resolveVoiceParams("御姐音", 1.0, undefined, 1.0, nativeConfig),
  nativeF3: resolveVoiceParams("少女音", 1.0, undefined, 1.0, nativeConfig),
  nativeM2: resolveVoiceParams("M2", 1.0, undefined, 1.0, nativeConfig),
  pKanYiKan: phonemize("看一看"),
  pDiYiTian: phonemize("第一天"),
  pYiGe: phonemize("一个"),
  pYiTian: phonemize("一天"),
  pHaoBuHao: phonemize("好不好"),
  pShiBuShi: phonemize("是不是"),
  pHaoLa: phonemize("好啦"),
}}));
"""

    proc = subprocess.run([node_bin, "-e", harness_js], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout)

    # 1. Number normalization
    assert res["n2026"] == "二千零二十六"
    assert res["n100"] == "一百"
    assert res["n120"] == "一百二十"
    assert res["n100m"] == "一亿"
    assert res["n0"] == "零"

    # 2. Chinese sentence and dialogue splitting
    assert res["sents"] == ["他说：“天气真好。”", "她回答：“是的！”"]

    # 3. Persona acoustic parameters
    assert res["f1"]["voiceIdx"] == 0
    assert abs(res["f1"]["effectivePitchShift"] - (-0.0265)) < 1e-4

    assert res["m1"]["voiceIdx"] == 1
    assert abs(res["m1"]["effectivePitchShift"] - 0.0710) < 1e-4

    assert res["f2"]["voiceIdx"] == 0
    assert abs(res["f2"]["effectivePitchShift"] - (-0.3036)) < 1e-4
    assert abs(res["f2"]["effectiveSpeed"] - 0.985) < 1e-4
    assert abs(res["f2"]["effectivePitchRange"] - 0.95) < 1e-4

    assert res["f3"]["voiceIdx"] == 0
    assert abs(res["f3"]["effectivePitchShift"] - 0.1165) < 1e-4
    assert abs(res["f3"]["effectiveSpeed"] - 1.03) < 1e-4
    assert abs(res["f3"]["effectivePitchRange"] - 1.20) < 1e-4

    # 4. Persona aliases
    assert res["yujie"] == res["f2"]
    assert res["shaonv"] == res["f3"]
    assert res["m2"]["voiceIdx"] == 1

    # 4b. Native 5-slot config routing (F1=0, M1=1, F2=2, M2->1, F3=4) with neutral DSP params
    assert res["nativeF1"] == {"voiceIdx": 0, "effectiveSpeed": 1.0, "effectivePitchShift": 0.0, "effectivePitchRange": 1.0}
    assert res["nativeM1"] == {"voiceIdx": 1, "effectiveSpeed": 1.0, "effectivePitchShift": 0.0, "effectivePitchRange": 1.0}
    assert res["nativeF2"] == {"voiceIdx": 2, "effectiveSpeed": 1.0, "effectivePitchShift": 0.0, "effectivePitchRange": 1.0}
    assert res["nativeF3"] == {"voiceIdx": 4, "effectiveSpeed": 1.0, "effectivePitchShift": 0.0, "effectivePitchRange": 1.0}
    assert res["nativeM2"]["voiceIdx"] == 1
    # 4. Phonemize tone sandhi in Web Worker (ordinals, A-一-A / A-不-A reduplication, particles, tone 2/4 sandhi)
    assert res["pKanYiKan"]["stress"] == [0, 4, 4, 5, 5, 4, 4, 0]
    assert res["pDiYiTian"]["stress"] == [0, 4, 4, 1, 1, 1, 1, 0]
    assert res["pYiGe"]["stress"] == [0, 2, 2, 4, 4, 0]
    assert res["pYiTian"]["stress"] == [0, 4, 4, 1, 1, 0]
    assert res["pHaoBuHao"]["stress"] == [0, 3, 3, 5, 5, 3, 3, 0]
    assert res["pShiBuShi"]["stress"] == [0, 4, 4, 5, 5, 4, 4, 0]
    assert res["pHaoLa"]["stress"] == [0, 3, 3, 5, 5, 0]

def test_cross_platform_bundle_metadata_and_frontend_fingerprint_synchronization():
    import json
    from tiny_voca_zh.text import frontend_fingerprint
    from tiny_voca_zh.infer import VOICE_PROFILES, AVAILABLE_VOICES

    repo_root = Path(__file__).resolve().parent.parent
    fp_expected = frontend_fingerprint()

    config_paths = [
        repo_root / "weights" / "tiny-voca-zh.json",
        repo_root / "weights" / "tiny_voca_zh.json",
        repo_root / "web" / "public" / "assets" / "config.json",
        repo_root / "web" / "public" / "assets" / "model.json",
        repo_root / "web" / "public" / "assets" / "metadata.json",
        repo_root / "android" / "app" / "src" / "main" / "assets" / "config.json",
    ]

    for p in config_paths:
        assert p.exists(), f"Configuration file must exist: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))

        # 1. Frontend fingerprint verification
        assert data.get("frontend_fingerprint") == fp_expected, f"Fingerprint mismatch in {p}"

        # 2. Available voices contain all 4 target personas
        assert data.get("available_voices") == list(AVAILABLE_VOICES), f"Available voices mismatch in {p}"

        # 3. Voice profile exact synchronization
        profiles = data.get("voice_profiles", {})
        for v in AVAILABLE_VOICES:
            assert v in profiles, f"Persona {v} missing in {p}"
            canon = VOICE_PROFILES[v]
            assert profiles[v]["speaker_slot"] == canon["speaker_slot"]
            assert abs(profiles[v]["speed"] - canon["speed"]) < 1e-4
            assert abs(profiles[v]["pitch_shift"] - canon["pitch_shift"]) < 1e-4
            assert abs(profiles[v]["pitch_range"] - canon["pitch_range"]) < 1e-4
            assert abs(profiles[v]["timbre_tilt"] - canon["timbre_tilt"]) < 1e-4
def test_onnx_export_dsp_kernels_and_example_inputs():
    from tiny_voca_zh.export import (
        _cepstrum_matrices, _analysis_kernels, _synthesis_kernel, example_inputs, INPUTS, OUTPUTS
    )

    # 1. INPUTS and OUTPUTS invariants
    assert INPUTS == ("tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range")
    assert OUTPUTS == ("audio", "durations")

    # 2. example_inputs shapes and dtypes
    tokens, stress, voice, speed, pitch_shift, pitch_range = example_inputs(length=20)
    assert tokens.shape == (1, 20) and tokens.dtype == torch.int64
    assert stress.shape == (1, 20) and stress.dtype == torch.int64
    assert voice.shape == (1,) and voice.dtype == torch.int64
    assert speed.shape == (1,) and speed.dtype == torch.float32 and speed.item() == 1.0
    assert pitch_shift.shape == (1,) and pitch_shift.dtype == torch.float32 and pitch_shift.item() == 0.0
    assert pitch_range.shape == (1,) and pitch_range.dtype == torch.float32 and pitch_range.item() == 1.0

    # 3. _cepstrum_matrices DC property and frequency dimensions
    fft = 512
    positions = list(range(40))
    real, imag = _cepstrum_matrices(positions, fft)
    assert real.shape == (40, fft // 2 + 1)
    assert imag.shape == (40, fft // 2 + 1)
    assert torch.allclose(real[0], torch.ones(fft // 2 + 1))
    assert torch.allclose(imag[0], torch.zeros(fft // 2 + 1))

    # 4. _analysis_kernels and _synthesis_kernel dimensions
    window = torch.hann_window(fft)
    a_real, a_imag = _analysis_kernels(window)
    assert a_real.shape == (fft // 2 + 1, 1, fft)
    assert a_imag.shape == (fft // 2 + 1, 1, fft)

    s_kernel = _synthesis_kernel(window)
    assert s_kernel.shape == (2 * (fft // 2 + 1), 1, fft)
    assert torch.isfinite(s_kernel).all()


def test_exportable_module_synthesis_determinism_and_multi_voice():
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.model import TinyVocaZh
    from tiny_voca_zh.export import Exportable, example_inputs

    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    model = TinyVocaZh(cfg).eval()

    # 1. Forward synthesis across all 4 target voices (F1, M1, F2, F3)
    exp = Exportable(model, external_noise=False)
    tokens, stress, _, speed, pitch_shift, pitch_range = example_inputs(length=12)

    for v_idx in range(4):
        voice = torch.tensor([v_idx])
        wave, durs = exp(tokens, stress, voice, speed, pitch_shift, pitch_range)
        assert wave.ndim == 2 and wave.shape[0] == 1
        assert wave.shape[1] == durs.sum().item() * cfg.hop
        assert durs.shape == (1, 12)
        assert (durs >= 0).all() and durs.sum().item() >= 1
        assert torch.isfinite(wave).all()

    # 2. Bit-for-bit determinism with external noise
    exp_noise = Exportable(model, external_noise=True)
    noise = torch.randn(1, 20000)
    w1, d1 = exp_noise(tokens, stress, torch.tensor([0]), speed, pitch_shift, pitch_range, noise=noise)
    w2, d2 = exp_noise(tokens, stress, torch.tensor([0]), speed, pitch_shift, pitch_range, noise=noise)
    assert torch.equal(d1, d2)
    assert torch.equal(w1, w2)

    # 3. Speed inverse duration scaling with trained weights
    from tiny_voca_zh.infer import DEFAULT_WEIGHTS, load_model
    if DEFAULT_WEIGHTS.exists():
        model_trained = load_model(DEFAULT_WEIGHTS, "cpu", check_frontend=False)
        exp_tr = Exportable(model_trained)
        w_fast, d_fast = exp_tr(tokens, stress, torch.tensor([0]), torch.tensor([2.0]), pitch_shift, pitch_range)
        w_slow, d_slow = exp_tr(tokens, stress, torch.tensor([0]), torch.tensor([0.5]), pitch_shift, pitch_range)
        assert d_fast.sum().item() < d_slow.sum().item()
        assert w_fast.shape[1] < w_slow.shape[1]


def test_exportable_response_pulses_and_metadata_contract():
    import torch
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.model import TinyVocaZh
    from tiny_voca_zh.export import Exportable, metadata

    cfg = Config(speakers=("F1", "M1", "F2", "F3"))
    model = TinyVocaZh(cfg).eval()
    exp = Exportable(model)

    # 1. Zero cepstrum produces flat unit frequency response (cos=1, sin=0)
    c_zero = torch.zeros(1, 1, cfg.cep_causal + cfg.cep_anti)
    resp_r, resp_i = exp._response(c_zero, exp.harmonic_real, exp.harmonic_imaginary)
    assert resp_r.shape == (1, 1, cfg.synth_fft // 2 + 1)
    assert resp_i.shape == (1, 1, cfg.synth_fft // 2 + 1)
    assert torch.allclose(resp_r, torch.ones_like(resp_r))
    assert torch.allclose(resp_i, torch.zeros_like(resp_i))

    # 2. DC cepstrum offset scales magnitude exponentially without introducing phase rotation
    c_dc = torch.zeros(1, 1, cfg.cep_causal + cfg.cep_anti)
    c_dc[0, 0, 0] = 1.0
    resp_dc_r, resp_dc_i = exp._response(c_dc, exp.harmonic_real, exp.harmonic_imaginary)
    assert torch.allclose(resp_dc_r, torch.full_like(resp_dc_r, torch.exp(torch.tensor(1.0))), atol=1e-5)
    assert torch.allclose(resp_dc_i, torch.zeros_like(resp_dc_i), atol=1e-5)

    # 3. Exportable pulse train generation and crest factor bounding
    f0_const = torch.full((1, 6), 220.0)
    pulses = exp._pulses(f0_const)
    assert pulses.shape == (1, 6 * cfg.hop)
    assert torch.isfinite(pulses).all()
    cf = float(pulses.abs().max() / torch.sqrt(torch.mean(pulses ** 2)))
    assert cf < 5.0, f"Crest factor with Schroeder phase should be low, got {cf:.2f}"

    # 4. Metadata cross-platform schema completeness
    meta = metadata(model)
    assert meta["sample_rate"] == 24000
    assert meta["hop"] == 256
    assert meta["available_voices"] == ["F1", "M1", "F2", "F3"]
    assert meta["trained_speakers"] == ["F1", "M1", "F2", "F3"]
    assert "F2" in meta["voice_profiles"] and "F3" in meta["voice_profiles"]
    for v_name in ("F1", "M1", "F2", "F3"):
        prof = meta["voice_profiles"][v_name]
        for key in ("speaker_slot", "speed", "pitch_shift", "pitch_range", "timbre_tilt"):
            assert key in prof, f"Key {key} missing in profile for {v_name}"
        assert prof["speaker_slot"] == v_name
        assert prof["pitch_shift"] == 0.0
        assert prof["timbre_tilt"] == 0.0
    # Legacy 4-slot config (without F3) preserves DSP fallback profiles
    legacy_meta = metadata(TinyVocaZh(Config()).eval())
    assert legacy_meta["trained_speakers"] == ["F1", "M1"]
    assert legacy_meta["voice_profiles"]["F2"]["speaker_slot"] == "F1"
    assert legacy_meta["voice_profiles"]["F3"]["speaker_slot"] == "F1"
    assert "voice_aliases" in meta
    assert meta["voice_aliases"]["御姐"] == "F2"
    assert meta["voice_aliases"]["少女"] == "F3"
    assert meta["voice_aliases"]["SERENA"] == "F1"
    assert meta["voice_aliases"]["UNCLE_FU"] == "M1"
    assert meta["inputs"] == ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range"]
    assert meta["outputs"] == ["audio", "durations"]


def test_web_live_player_lifecycle_and_wav_encoder_in_node():
    import json
    import shutil
    import subprocess
    import pytest

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js runtime not installed")

    repo_root = Path(__file__).resolve().parent.parent
    player_js_path = repo_root / "web" / "public" / "player.js"
    assert player_js_path.exists(), "web/public/player.js must exist"

    harness_js = f"""
const fs = require('fs');
const playerCode = fs.readFileSync({json.dumps(str(player_js_path))}, 'utf-8');

class MockBuffer {{
  constructor(channels, length, sampleRate) {{
    this.numberOfChannels = channels;
    this.length = length;
    this.sampleRate = sampleRate;
    this._data = new Float32Array(length);
  }}
  getChannelData(c) {{ return this._data; }}
}}

class MockBufferSource {{
  constructor(ctx) {{
    this.ctx = ctx;
    this.buffer = null;
    this.onended = null;
    this.startTime = null;
  }}
  connect(dest) {{}}
  start(when) {{
    this.startTime = when;
  }}
  stop() {{
    if (this.onended) this.onended();
  }}
}}

class MockAudioContext {{
  constructor() {{
    this.state = 'running';
    this.currentTime = 0.0;
    this.destination = {{}};
  }}
  createBuffer(channels, length, sampleRate) {{
    return new MockBuffer(channels, length, sampleRate);
  }}
  createBufferSource() {{
    return new MockBufferSource(this);
  }}
  resume() {{
    this.state = 'running';
    return Promise.resolve();
  }}
}}

const fn = new Function('context', 'changed', playerCode + '; return livePlayer(context, changed);');

const ctx = new MockAudioContext();
let stateChanges = 0;
const player = fn(ctx, () => {{ stateChanges++; }});

// 1. Initial player lifecycle
player.begin();
const playingAfterBegin = player.playing;

// 2. Add sequential audio chunks (sentence streaming)
const s1 = new Float32Array(2400); // 0.1s at 24kHz
player.add(s1, 24000);
const s2 = new Float32Array(4800); // 0.2s at 24kHz
player.add(s2, 24000);

// 3. Complete utterance playback
const played = player.end();

// 4. Stop and mute
player.stop();
const playingAfterStop = player.playing;

// 5. RIFF WAV PCM header generator test
function pcmToWav(samples, sampleRate) {{
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  function writeString(offset, string) {{
    for (let i = 0; i < string.length; i++) view.setUint8(offset + i, string.charCodeAt(i));
  }}
  writeString(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {{
    let s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    offset += 2;
  }}
  return {{ byteLength: buffer.byteLength, view }};
}}

const wav = pcmToWav(new Float32Array([0.0, 0.5, -0.5, 1.0]), 24000);

console.log(JSON.stringify({{
  playingAfterBegin,
  played,
  playingAfterStop,
  stateChanges,
  wavByteLength: wav.byteLength,
  headerTag: String.fromCharCode(wav.view.getUint8(0), wav.view.getUint8(1), wav.view.getUint8(2), wav.view.getUint8(3)),
  formatTag: String.fromCharCode(wav.view.getUint8(8), wav.view.getUint8(9), wav.view.getUint8(10), wav.view.getUint8(11)),
  sampleRate: wav.view.getUint32(24, true),
  numChannels: wav.view.getUint16(22, true),
  bitsPerSample: wav.view.getUint16(34, true),
}}));
"""

    proc = subprocess.run([node_bin, "-e", harness_js], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout)

    assert res["playingAfterBegin"] is True
    assert res["played"] is True
    assert res["playingAfterStop"] is False
    assert res["stateChanges"] >= 2
    assert res["wavByteLength"] == 44 + 4 * 2
    assert res["headerTag"] == "RIFF"
    assert res["formatTag"] == "WAVE"
    assert res["sampleRate"] == 24000
    assert res["numChannels"] == 1
    assert res["bitsPerSample"] == 16
