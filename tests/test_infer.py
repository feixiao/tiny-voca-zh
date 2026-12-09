import numpy as np
import torch
from tiny_voca_zh.config import Config
import pytest
from tiny_voca_zh.infer import (
    sentences, finished, split_long_clause, limit_peak, speak, speak_text,
    _resolve_speaker, AVAILABLE_VOICES
)
from tiny_voca_zh.model import TinyVocaZh


def test_sentences_split():
    text = "第一句话。第二句话！第三句话？还有一句话"
    sents = sentences(text)
    assert len(sents) == 4
    assert sents[0] == "第一句话。"
    assert sents[1] == "第二句话！"
    assert sents[2] == "第三句话？"
    assert sents[3] == "还有一句话"
    dialogue = '她说：“你好！”然后离开了。'
    s_dia = sentences(dialogue)
    assert len(s_dia) == 2
    assert s_dia[0] == '她说：“你好！”'
    assert s_dia[1] == '然后离开了。'


def test_finished_punctuation():
    assert finished("你好") == "你好。"
    assert finished("你好。") == "你好。"
    assert finished("真的吗？") == "真的吗？"
    assert finished("太棒了！") == "太棒了！"
    assert finished("好的，") == "好的，"

def test_split_long_clause():
    # Clause with commas
    c1 = "职场如战场，决策需要理智与远见，沉稳取胜。"
    res1 = split_long_clause(c1)
    assert res1 == ["职场如战场，", "决策需要理智与远见，", "沉稳取胜。"]

    # Clause with dash
    c2 = "坚持信念——绝不放弃。"
    res2 = split_long_clause(c2)
    assert res2 == ["坚持信念——", "绝不放弃。"]

    # Continuous clause bisecting
    c3 = "一二三四五六七八"
    res3 = split_long_clause(c3)
    assert res3 == ["一二三四", "五六七八"]

    # Single character clause
    assert split_long_clause("好") == ["好"]
    # Clause with colon
    c4 = "会议纪要：项目进展良好，下周上线。"
    res4 = split_long_clause(c4)
    assert res4 == ["会议纪要：", "项目进展良好，", "下周上线。"]

def test_limit_peak():
    # 1. Wave under 0.99 remains unchanged
    w1 = torch.tensor([0.2, -0.5, 0.8])
    assert torch.equal(limit_peak(w1, 0.99), w1)

    # 2. Wave over 0.99 scaled down
    w2 = torch.tensor([0.5, -1.5, 0.2])
    scaled = limit_peak(w2, 0.99)
    assert scaled.abs().max().item() <= 0.99001
    assert abs(scaled.abs().max().item() - 0.99) < 1e-4

    # 3. All zeros does not divide by zero or yield NaN
    w_zeros = torch.zeros(100)
    assert torch.equal(limit_peak(w_zeros, 0.99), w_zeros)

    # 4. Custom peak threshold
    w_custom = torch.tensor([1.0, -0.8])
    scaled_custom = limit_peak(w_custom, peak=0.5)
    assert abs(scaled_custom.abs().max().item() - 0.5) < 1e-4

    # 5. 2D batch tensor peak scaling
    w_2d = torch.tensor([[0.5, -1.8], [1.2, -0.3]])
    scaled_2d = limit_peak(w_2d, peak=0.99)
    assert scaled_2d.abs().max().item() <= 0.99001

    # 6. Peak protection across all 4 personas under extreme pitch modulation
    cfg = Config()
    model = TinyVocaZh(cfg).eval()
    for v in ("F1", "M1", "F2", "F3"):
        w, _, _ = speak(model, "测试极端音高参数下的峰值限幅保护。", voice=v, pitch_shift=1.5, pitch_range=2.0)
        assert torch.isfinite(w).all()
        assert w.abs().max().item() <= 0.99001

def test_speak_single_and_text():
    cfg = Config()
    model = TinyVocaZh(cfg).eval()

    # Single utterance
    wave, phones, details = speak(model, "你好，世界！", voice="F1")
    assert wave.ndim == 1
    assert len(wave) > 0
    assert torch.isfinite(wave).all()

    # F2 and F3 persona synthesis
    wave_f2, _, details_f2 = speak(model, "你好，世界！", voice="F2")
    assert torch.isfinite(wave_f2).all()
    assert wave_f2.abs().max().item() <= 0.99001

    wave_f3, _, details_f3 = speak(model, "你好，世界！", voice="F3")
    assert torch.isfinite(wave_f3).all()
    assert wave_f3.abs().max().item() <= 0.99001

    # Verify physical acoustic separation: F2 (御姐) has higher low-energy ratio and lower pitch than F3 (少女)
    fft_f2 = torch.fft.rfft(wave_f2)
    fft_f3 = torch.fft.rfft(wave_f3)
    mid = min(fft_f2.shape[-1], fft_f3.shape[-1]) // 4
    low_f2 = (fft_f2[:mid].abs().sum() / fft_f2.abs().sum().clamp_min(1e-6)).item()
    low_f3 = (fft_f3[:mid].abs().sum() / fft_f3.abs().sum().clamp_min(1e-6)).item()
    assert low_f2 > low_f3, f"F2 low-energy ratio ({low_f2:.3f}) should exceed F3 ({low_f3:.3f})"

    f0_f2 = (cfg.pitch_reference_hz * torch.exp(details_f2["pitch"])).cpu().numpy()
    f0_f3 = (cfg.pitch_reference_hz * torch.exp(details_f3["pitch"])).cpu().numpy()
    assert np.median(f0_f2) < np.median(f0_f3), f"F2 pitch ({np.median(f0_f2):.1f}) should be lower than F3 ({np.median(f0_f3):.1f})"

    # Overridden timbre_tilt
    wave_custom, _, _ = speak(model, "你好，世界！", voice="F1", timbre_tilt=0.2)
    assert torch.isfinite(wave_custom).all()

    # Multi-sentence text
    long_text = "第一句测试。第二句测试！第三句测试？"
    full_wave, utts = speak_text(model, long_text, voice="M1")
    assert len(utts) == 3
    assert full_wave.ndim == 1
    assert full_wave.abs().max().item() <= 0.99001

    full_wave_f2, utts_f2 = speak_text(model, long_text, voice="F2")
    assert len(utts_f2) == 3
    assert full_wave_f2.ndim == 1
    assert torch.isfinite(full_wave_f2).all()

    full_wave_f3, utts_f3 = speak_text(model, long_text, voice="F3")
    assert len(utts_f3) == 3
    assert full_wave_f3.ndim == 1
    assert torch.isfinite(full_wave_f3).all()

    # Long paragraph with dialogue quotes and colon clauses across F2 and F3
    para = "她说：“你好呀，欢迎来到开源世界！”他回答：“非常感谢！”会议纪要：项目进展良好，下周上线。"
    para_f2, utts_dia_f2 = speak_text(model, para, voice="F2")
    para_f3, utts_dia_f3 = speak_text(model, para, voice="F3")
    assert len(utts_dia_f2) == 3 and len(utts_dia_f3) == 3
    assert para_f2.ndim == 1 and torch.isfinite(para_f2).all()
    assert para_f3.ndim == 1 and torch.isfinite(para_f3).all()
    assert para_f2.abs().max().item() <= 0.99001
    assert para_f3.abs().max().item() <= 0.99001

    # Automatic clause splitting when token length exceeds max_tokens - 10
    cfg_small = Config(max_tokens=25)
    model_small = TinyVocaZh(cfg_small).eval()
    clause_text = "职场如战场，决策需要理智与远见，沉稳取胜。"
    clause_wave, clause_utts = speak_text(model_small, clause_text, voice="F2")
    assert len(clause_utts) == 3
    assert clause_wave.ndim == 1 and torch.isfinite(clause_wave).all()

    # Streaming generator synthesis matches speak_text exactly across all 4 personas
    from tiny_voca_zh.infer import speak_stream
    for v in ("F1", "M1", "F2", "F3"):
        stream_chunks = []
        stream_utts = []
        chunks_no_peak = []
        for w_c, p_c, _ in speak_stream(model, "你好！今天天气真好。我们一起出发吧！", voice=v):
            stream_chunks.append(w_c)
            stream_utts.append(p_c)
            assert torch.isfinite(w_c).all()
        assert len(stream_utts) == 3
        for w_raw, _, _ in speak_stream(model, "你好！今天天气真好。我们一起出发吧！", voice=v, peak=None):
            chunks_no_peak.append(w_raw)
            # Boundary transients at sentence transitions must be smooth (<= 0.20)
            assert w_raw[:10].abs().max().item() <= 0.20
            assert w_raw[-10:].abs().max().item() <= 0.20
        full_w, full_u = speak_text(model, "你好！今天天气真好。我们一起出发吧！", voice=v)
        full_raw, _ = speak_text(model, "你好！今天天气真好。我们一起出发吧！", voice=v, peak=None)
        assert len(full_u) == 3
        cat_stream = torch.cat(stream_chunks, dim=-1)
        cat_raw = torch.cat(chunks_no_peak, dim=-1)
        assert cat_stream.shape == full_w.shape
        assert torch.isfinite(cat_stream).all()
        assert torch.equal(cat_raw, full_raw), f"Exact raw stream concatenation identity failed for {v}"
def test_resolve_speaker_and_restrictions():
    cfg = Config()
    model = TinyVocaZh(cfg).eval()

    assert AVAILABLE_VOICES == ("F1", "M1", "F2", "F3")
    assert _resolve_speaker(model, "F1") == 0
    assert _resolve_speaker(model, "f1") == 0
    assert _resolve_speaker(model, "female") == 0
    assert _resolve_speaker(model, "FEMALE") == 0
    assert _resolve_speaker(model, "标准女声") == 0
    assert _resolve_speaker(model, "女声") == 0

    assert _resolve_speaker(model, "M1") == 1
    assert _resolve_speaker(model, "m1") == 1
    assert _resolve_speaker(model, "male") == 1
    assert _resolve_speaker(model, "MALE") == 1
    assert _resolve_speaker(model, "标准男声") == 1
    assert _resolve_speaker(model, "男声") == 1

    # F2 (御姐音) and F3 (少女音) are supported
    assert _resolve_speaker(model, "F2") == 0
    assert _resolve_speaker(model, "yujie") == 0
    assert _resolve_speaker(model, "御姐") == 0
    assert _resolve_speaker(model, "御姐音") == 0
    assert _resolve_speaker(model, "F3") == 0
    assert _resolve_speaker(model, "shaonv") == 0
    assert _resolve_speaker(model, "少女") == 0
    assert _resolve_speaker(model, "少女音") == 0

    from tiny_voca_zh.infer import resolve_voice_profile
    prof_f2 = resolve_voice_profile("F2")
    prof_f3 = resolve_voice_profile("F3")
    assert prof_f2["pitch_shift"] < prof_f3["pitch_shift"]
    assert prof_f2["timbre_tilt"] > prof_f3["timbre_tilt"]
    assert prof_f3["pitch_range"] > prof_f2["pitch_range"]
    assert prof_f3["speed"] > prof_f2["speed"]
    with pytest.raises(ValueError, match="not yet available"):
        _resolve_speaker(model, "M2")

    with pytest.raises(ValueError, match="Unknown voice"):
        _resolve_speaker(model, "UNKNOWN_VOICE")

def test_infer_cli_main(tmp_path, monkeypatch):
    from tiny_voca_zh.infer import main
    out_f2 = tmp_path / "f2.wav"
    out_f3 = tmp_path / "f3.wav"

    monkeypatch.setattr("sys.argv", ["tiny-voca-zh-speak", "--text", "测试御姐语音。", "--voice", "F2", "--output", str(out_f2)])
    main()
    assert out_f2.exists() and out_f2.stat().st_size > 1000

    monkeypatch.setattr("sys.argv", ["tiny-voca-zh-speak", "--text", "测试少女语音。", "--voice", "F3", "--output", str(out_f3)])
    main()
    assert out_f3.exists() and out_f3.stat().st_size > 1000
    out_f1 = tmp_path / "f1.wav"
    monkeypatch.setattr("sys.argv", ["tiny-voca-zh-speak", "--text", "测试标准女声语音。", "--voice", "标准女声", "--output", str(out_f1)])
    main()
    assert out_f1.exists() and out_f1.stat().st_size > 1000

    out_m1 = tmp_path / "m1.wav"
    monkeypatch.setattr("sys.argv", ["tiny-voca-zh-speak", "--text", "测试标准男声语音。", "--voice", "标准男声", "--output", str(out_m1)])
    main()
    assert out_m1.exists() and out_m1.stat().st_size > 1000


    out_tilt = tmp_path / "tilt.wav"
    monkeypatch.setattr("sys.argv", [
        "tiny-voca-zh-speak",
        "--text", "测试音色微调倾斜度。",
        "--voice", "F2",
        "--timbre-tilt", "0.45",
        "--speed", "1.1",
        "--output", str(out_tilt)
    ])
    main()
    assert out_tilt.exists() and out_tilt.stat().st_size > 1000

    txt_file = tmp_path / "script.txt"
    txt_file.write_text("从文本文件读取并合成语音测试。", encoding="utf-8")
    out_txt = tmp_path / "from_file.wav"
    monkeypatch.setattr("sys.argv", [
        "tiny-voca-zh-speak",
        "--text-file", str(txt_file),
        "--voice", "F2",
        "--output", str(out_txt)
    ])
    main()
    assert out_txt.exists() and out_txt.stat().st_size > 1000
    import soundfile as sf
    out_device_peak = tmp_path / "dev_peak.wav"
    monkeypatch.setattr("sys.argv", [
        "tiny-voca-zh-speak",
        "--text", "测试设备与峰值限幅参数。",
        "--voice", "F3",
        "--device", "cpu",
        "--peak", "0.90",
        "--output", str(out_device_peak)
    ])
    main()
    assert out_device_peak.exists() and out_device_peak.stat().st_size > 1000
    w_loaded, _ = sf.read(str(out_device_peak))
    assert np.max(np.abs(w_loaded)) <= 0.9001
def test_generate_audio_cli(tmp_path, monkeypatch):
    import soundfile as sf
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.generate_audio import main as gen_main
    out_wav_f1 = tmp_path / "gen_f1.wav"
    monkeypatch.setattr("sys.argv", ["generate_audio.py", "--text", "生成女声音频测试。", "--voice", "F1", "--output", str(out_wav_f1)])
    gen_main()
    assert out_wav_f1.exists() and out_wav_f1.stat().st_size > 1000

    out_wav_m1 = tmp_path / "gen_m1.wav"
    monkeypatch.setattr("sys.argv", ["generate_audio.py", "--text", "生成男声音频测试。", "--voice", "M1", "--output", str(out_wav_m1)])
    gen_main()
    assert out_wav_m1.exists() and out_wav_m1.stat().st_size > 1000

    out_wav_f2 = tmp_path / "gen_yujie.wav"
    monkeypatch.setattr("sys.argv", ["generate_audio.py", "--text", "生成御姐音频测试。", "--voice", "御姐音", "--output", str(out_wav_f2)])
    gen_main()
    assert out_wav_f2.exists() and out_wav_f2.stat().st_size > 1000

    out_wav_f3 = tmp_path / "gen_shaonv.wav"
    monkeypatch.setattr("sys.argv", ["generate_audio.py", "--text", "生成少女音频测试。", "--voice", "少女音", "--output", str(out_wav_f3)])
    gen_main()
    assert out_wav_f3.exists() and out_wav_f3.stat().st_size > 1000

    out_wav_tilt = tmp_path / "gen_tilt.wav"
    monkeypatch.setattr("sys.argv", ["generate_audio.py", "--text", "生成倾斜微调音频测试。", "--voice", "F2", "--timbre-tilt", "0.4", "--output", str(out_wav_tilt)])
    gen_main()
    assert out_wav_tilt.exists() and out_wav_tilt.stat().st_size > 1000

    txt_file_gen = tmp_path / "script_gen.txt"
    txt_file_gen.write_text("从文本文件批量生成音频测试。", encoding="utf-8")
    out_wav_file = tmp_path / "gen_from_file.wav"
    monkeypatch.setattr("sys.argv", [
        "generate_audio.py",
        "--text-file", str(txt_file_gen),
        "--voice", "F3",
        "--output", str(out_wav_file)
    ])
    gen_main()
    assert out_wav_file.exists() and out_wav_file.stat().st_size > 1000

    # Test explicit checkpoint argument
    mock_ckpt = tmp_path / "mock_ckpt.pt"
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.model import TinyVocaZh
    torch.save({
        "model": TinyVocaZh(Config()).state_dict(),
        "config": Config().to_dict(),
        "step": 100,
        "format": 4,
    }, str(mock_ckpt))
    out_wav_ckpt = tmp_path / "gen_with_ckpt.wav"
    monkeypatch.setattr("sys.argv", [
        "generate_audio.py",
        "--text", "使用指定检查点生成御姐音测试。",
        "--checkpoint", str(mock_ckpt),
        "--voice", "F2",
        "--output", str(out_wav_ckpt)
    ])
    gen_main()
    assert out_wav_ckpt.exists() and out_wav_ckpt.stat().st_size > 1000
    # Test generate_audio.py with device and peak parameters
    out_wav_peak = tmp_path / "gen_peak.wav"
    monkeypatch.setattr("sys.argv", [
        "generate_audio.py",
        "--text", "测试生成脚本的峰值保护与设备参数。",
        "--voice", "F3",
        "--device", "cpu",
        "--peak", "0.92",
        "--output", str(out_wav_peak)
    ])
    gen_main()
    assert out_wav_peak.exists() and out_wav_peak.stat().st_size > 1000
    w_gen_peak, _ = sf.read(str(out_wav_peak))
    assert np.max(np.abs(w_gen_peak)) <= 0.9201
def test_evaluate_script_cli(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.evaluate import main as eval_main

    test_jsonl = tmp_path / "test.jsonl"
    test_jsonl.write_text(
        json.dumps({"id": "test_f1", "speaker": "F1", "text": "播音女声音质评测。"}) + "\n" +
        json.dumps({"id": "test_m1", "speaker": "M1", "text": "沉稳男声音质评测。"}) + "\n" +
        json.dumps({"id": "test_f2", "speaker": "F2", "text": "御姐音评测。"}) + "\n" +
        json.dumps({"id": "test_f3", "speaker": "F3", "text": "少女音评测。"}) + "\n",
        encoding="utf-8"
    )
    out_dir = tmp_path / "eval_out"
    monkeypatch.setattr("sys.argv", [
        "evaluate.py",
        "--test-set", str(test_jsonl),
        "--output-dir", str(out_dir),
        "--no-asr"
    ])
    eval_main()
    report_file = out_dir / "report.json"
    assert report_file.exists()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["total_sentences"] == 4
    assert report["total_audio_sec"] > 0
    assert report["mean_rtf"] > 0
    speakers = [item["speaker"] for item in report["items"]]
    assert speakers == ["F1", "M1", "F2", "F3"]
    for item in report["items"]:
        wav_path = out_dir / item["wav_path"]
        assert wav_path.exists() and wav_path.stat().st_size > 1000
        assert item["peak"] <= 0.999
        assert not item["clipping"]
        assert item["rtf"] > 0

    # Test evaluate.py with --voice F2 --override-voice --limit 2
    out_dir_f2 = tmp_path / "eval_out_f2"
    monkeypatch.setattr("sys.argv", [
        "evaluate.py",
        "--test-set", str(test_jsonl),
        "--output-dir", str(out_dir_f2),
        "--voice", "F2",
        "--override-voice",
        "--limit", "2",
        "--no-asr"
    ])
    eval_main()
    report_f2 = json.loads((out_dir_f2 / "report.json").read_text(encoding="utf-8"))
    assert report_f2["total_sentences"] == 2
    assert all(item["speaker"] == "F2" for item in report_f2["items"])

    # Test evaluate.py with --voice F3 filter
    out_dir_f3 = tmp_path / "eval_out_f3"
    monkeypatch.setattr("sys.argv", [
        "evaluate.py",
        "--test-set", str(test_jsonl),
        "--output-dir", str(out_dir_f3),
        "--voice", "F3",
        "--no-asr"
    ])
    eval_main()
    report_f3 = json.loads((out_dir_f3 / "report.json").read_text(encoding="utf-8"))
    assert report_f3["total_sentences"] == 1
    assert report_f3["items"][0]["speaker"] == "F3"
    # Test evaluate.py with voice alias filter (yujie -> F2)
    out_dir_alias = tmp_path / "eval_out_alias"
    monkeypatch.setattr("sys.argv", [
        "evaluate.py",
        "--test-set", str(test_jsonl),
        "--output-dir", str(out_dir_alias),
        "--voice", "yujie",
        "--no-asr"
    ])
    eval_main()
    report_alias = json.loads((out_dir_alias / "report.json").read_text(encoding="utf-8"))
    assert report_alias["total_sentences"] == 1
    assert report_alias["items"][0]["speaker"] == "F2"

    # Test evaluate.py with voice alias override (少女 -> F3)
    out_dir_alias_ov = tmp_path / "eval_out_alias_ov"
    monkeypatch.setattr("sys.argv", [
        "evaluate.py",
        "--test-set", str(test_jsonl),
        "--output-dir", str(out_dir_alias_ov),
        "--voice", "少女",
        "--override-voice",
        "--limit", "2",
        "--no-asr"
    ])
    eval_main()
    report_alias_ov = json.loads((out_dir_alias_ov / "report.json").read_text(encoding="utf-8"))
    assert report_alias_ov["total_sentences"] == 2
    assert all(item["speaker"] == "F3" for item in report_alias_ov["items"])
def test_golden_test_set_integrity_and_evaluation(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.evaluate import main as eval_main

    golden_path = Path(repo_root) / "data" / "golden_test_set.jsonl"
    assert golden_path.exists(), "data/golden_test_set.jsonl must exist"
    sentences = [json.loads(line) for line in golden_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(sentences) == 12
    spks = {s["speaker"] for s in sentences}
    assert spks == {"F1", "M1", "F2", "F3"}

    # Test running evaluation on full golden set without ASR
    out_dir = tmp_path / "golden_eval_out"
    monkeypatch.setattr("sys.argv", [
        "evaluate.py",
        "--test-set", str(golden_path),
        "--output-dir", str(out_dir),
        "--no-asr",
    ])
    eval_main()
    report_file = out_dir / "report.json"
    assert report_file.exists()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["total_sentences"] == 12
    speakers = {item["speaker"] for item in report["items"]}
    assert speakers == {"F1", "M1", "F2", "F3"}
    assert all(item["duration_sec"] > 0 for item in report["items"])
    assert all(item["rtf"] > 0 for item in report["items"])

def test_speak_all_available_voices_and_aliases():
    cfg = Config()
    model = TinyVocaZh(cfg).eval()
    aliases_to_test = (
        "F1", "FEMALE", "SERENA", "标准女声", "女声",
        "M1", "MALE", "UNCLE_FU", "标准男声", "男声",
        "F2", "YUJIE", "VIVIAN", "ELENA", "御姐", "御姐音",
        "F3", "SHAONV", "MIA", "ANNA", "少女", "少女音",
    )
    for v in aliases_to_test:
        wave, phones, details = speak(model, "测试多发音人别名。", voice=v)
        assert wave.ndim == 1 and len(wave) > 0
        assert torch.isfinite(wave).all()
        assert wave.abs().max().item() <= 0.99001

def test_design_voice_candidates_cli(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.design_voice_candidates import main as design_main

    cand_dir = tmp_path / "candidates"
    freeze_dir = tmp_path / "references"
    monkeypatch.setattr("sys.argv", [
        "design_voice_candidates.py",
        "--output-dir", str(cand_dir),
        "--voices", "F2,F3",
        "--freeze-references", str(freeze_dir),
    ])
    design_main()

    meta_file = cand_dir / "candidates.json"
    assert meta_file.exists()
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["total_candidates"] == 12
    assert (freeze_dir / "yujie_ref.wav").exists()
    assert (freeze_dir / "shaonv_ref.wav").exists()
    # Test design_voice_candidates.py with Chinese voice aliases and device
    cand_dir_alias = tmp_path / "cand_alias"
    monkeypatch.setattr("sys.argv", [
        "design_voice_candidates.py",
        "--output-dir", str(cand_dir_alias),
        "--voices", "御姐,少女",
        "--device", "cpu",
    ])
    design_main()
    meta_alias = json.loads((cand_dir_alias / "candidates.json").read_text(encoding="utf-8"))
    assert meta_alias["total_candidates"] == 12
    assert meta_alias["voices"] == ["F2", "F3"]


def test_design_voice_candidates_four_voices_and_checkpoint_loading(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.design_voice_candidates import main as design_main
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.model import TinyVocaZh

    # 1. Create a lightweight test checkpoint
    ckpt_path = tmp_path / "mock_weights.pt"
    m = TinyVocaZh(Config()).eval()
    torch.save({"step": 12345, "model": m.state_dict(), "config": m.config.to_dict()}, ckpt_path)

    cand_dir = tmp_path / "cand_4spk"
    freeze_dir = tmp_path / "freeze_4spk"
    monkeypatch.setattr("sys.argv", [
        "design_voice_candidates.py",
        "--checkpoint", str(ckpt_path),
        "--output-dir", str(cand_dir),
        "--voices", "F1,M1,F2,F3",
        "--freeze-references", str(freeze_dir),
    ])
    design_main()

    meta_file = cand_dir / "candidates.json"
    assert meta_file.exists()
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["total_candidates"] == 14
    assert meta["voices"] == ["F1", "M1", "F2", "F3"]
    assert meta["sample_rate"] == 24000

    # 2. Check all generated wav files exist and duration > 0
    for cand in meta["candidates"]:
        wav_path = cand_dir / cand["filename"]
        assert wav_path.exists()
        assert wav_path.stat().st_size > 1000
        assert cand["duration_s"] > 0.0

    # 3. Check reference freezing
    assert (freeze_dir / "yujie_ref.wav").stat().st_size > 1000
    assert (freeze_dir / "shaonv_ref.wav").stat().st_size > 1000
    assert (freeze_dir / "serena_ref.wav").stat().st_size > 1000
    assert (freeze_dir / "uncle_fu_ref.wav").stat().st_size > 1000
def test_multi_voice_benchmark_cosine_distance_properties():
    import math
    import sys
    from pathlib import Path
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.benchmark_multi_voice import cosine_distance

    # Identical vectors -> 0.0
    v1 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert abs(cosine_distance(v1, v1)) < 1e-6
    assert abs(cosine_distance(v1, v1 * 2.5)) < 1e-6

    # Orthogonal vectors -> 1.0
    v2 = torch.tensor([1.0, 0.0, 0.0])
    v3 = torch.tensor([0.0, 1.0, 0.0])
    assert abs(cosine_distance(v2, v3) - 1.0) < 1e-6

    # Opposite vectors -> 2.0
    assert abs(cosine_distance(v2, -v2) - 2.0) < 1e-6

    # Zero vector handling does not divide by zero or NaN
    v_zero = torch.zeros(4)
    d_zero = cosine_distance(v_zero, v1)
    assert math.isfinite(d_zero)


def test_multi_voice_benchmark_cli_and_no_asr_execution(monkeypatch, capsys):
    import pytest
    from scripts.benchmark_multi_voice import main as bench_main

    # 1. Missing checkpoint exits with code 1
    monkeypatch.setattr("sys.argv", ["benchmark_multi_voice.py", "--checkpoint", "/non/existent/ckpt.pt"])
    with pytest.raises(SystemExit) as exc_info:
        bench_main()
    assert exc_info.value.code == 1

    # 2. Benchmark execution with --no-asr flag
    monkeypatch.setattr("sys.argv", ["benchmark_multi_voice.py", "--no-asr"])
    bench_main()
    captured = capsys.readouterr()
    assert "METRIC voice_error=" in captured.out
    assert "METRIC supported_voices=4" in captured.out
    assert "METRIC timbre_dist_f2_f3=" in captured.out
def test_infer_edge_cases_and_streaming_subclauses():
    import pytest
    from tiny_voca_zh.infer import (
        load_model, speak, speak_stream, speak_text, sentences,
        limit_peak, NothingToPronounce
    )

    # 1. Non-existent checkpoint path raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_model("/path/to/non_existent_tiny_voca_checkpoint.pt")

    # 2. limit_peak on empty tensor returns unchanged empty tensor
    empty_t = torch.tensor([])
    assert torch.equal(limit_peak(empty_t), empty_t)

    # 3. sentences on blank or punctuation-only string returns []
    assert sentences("   \n\t  ") == []
    assert sentences("。！？……") == []

    # 4. speak_stream on empty / unpronounceable text raises NothingToPronounce
    cfg_small = Config(max_tokens=30)
    model = TinyVocaZh(cfg_small).eval()

    with pytest.raises(NothingToPronounce):
        list(speak_stream(model, "   ??? ... !!!   "))

    # 5. speak on utterance exceeding max_tokens raises ValueError
    long_utterance = "汉语超轻量级语音合成系统" * (cfg_small.max_tokens + 2)
    with pytest.raises(ValueError, match="too long for one utterance"):
        speak(model, long_utterance)

    # 6. speak_stream and speak_text handle long clause splitting across all 4 personas
    clause_text = "职场如战场，决策需要理智与远见，沉稳取胜。"
    for v in ("F1", "M1", "F2", "F3"):
        chunks = list(speak_stream(model, clause_text, voice=v))
        assert len(chunks) == 3, f"Expected 3 sub-chunks for {v}"
        for w, p, d in chunks:
            assert w.ndim == 1 and w.shape[0] > 0
            assert torch.isfinite(w).all()

        joined, utts = speak_text(model, clause_text, voice=v)
        assert joined.ndim == 1 and joined.shape[0] > 0
        assert torch.isfinite(joined).all()
        assert joined.abs().max().item() <= 0.99001
        assert len(utts) == 3


def test_speak_text_multi_sentence_paragraph_and_seed_determinism():
    from tiny_voca_zh.infer import speak_text

    cfg = Config()
    model = TinyVocaZh(cfg).eval()
    model.duration.out.bias.data[0] = 2.0

    # 1. Multi-sentence paragraph containing varied punctuation marks and newlines
    paragraph = """
    第一句：职场如战场，决策需要理智与远见。
    第二句：今天天气真好呀，微风轻拂，阳光明媚！
    第三句：截至2026年11月，系统的运行效率大幅提升了百分之38点5？
    第四句；海纳百川，有容乃大；壁立千仞，无欲则刚。
    """

    for v in ("F1", "M1", "F2", "F3"):
        joined, utts = speak_text(model, paragraph, voice=v, seed=42)
        assert len(utts) >= 4, f"Expected >= 4 sentence utterances for {v}"
        assert joined.ndim == 1 and joined.shape[0] > 0
        assert torch.isfinite(joined).all()
        assert joined.abs().max().item() <= 0.99001

    # 2. Seed determinism: identical seed reproduces exact wave, different seed diverges
    sample_phrase = "固定随机数种子可复现性测试。"
    w_seed1, _ = speak_text(model, sample_phrase, voice="F2", seed=1001)
    w_seed2, _ = speak_text(model, sample_phrase, voice="F2", seed=1001)
    assert torch.equal(w_seed1, w_seed2), "Identical seed must produce identical wave"

    w_diff_seed, _ = speak_text(model, sample_phrase, voice="F2", seed=2002)
    assert not torch.equal(w_seed1, w_diff_seed), "Different seeds should produce divergent noise samples"

    # 3. Speed scaling: higher speed produces strictly fewer samples
    w_fast, _ = speak_text(model, sample_phrase, voice="F3", speed=1.5)
    w_slow, _ = speak_text(model, sample_phrase, voice="F3", speed=0.7)
    assert len(w_fast) < len(w_slow), f"Expected fast ({len(w_fast)}) < slow ({len(w_slow)})"
def test_infer_cli_error_handling_and_fallback_loading(tmp_path, monkeypatch):
    import pytest
    from tiny_voca_zh.infer import main

    # 1. Invalid voice argument raises ValueError
    monkeypatch.setattr("sys.argv", ["tiny-voca-zh-speak", "--voice", "INVALID_PERSONA"])
    with pytest.raises(ValueError, match="Unknown voice 'INVALID_PERSONA'"):
        main()

    # 2. Non-existent checkpoint path falls back to initialized model with warning
    out_fallback = tmp_path / "fallback_ckpt.wav"
    monkeypatch.setattr("sys.argv", [
        "tiny-voca-zh-speak",
        "--checkpoint", str(tmp_path / "non_existent_weights.pt"),
        "--text", "回退模型生成测试。",
        "--output", str(out_fallback)
    ])
    main()
    assert out_fallback.exists() and out_fallback.stat().st_size > 1000

    # 3. Non-existent text-file falls back to --text parameter
    out_missing_txt = tmp_path / "fallback_text.wav"
    monkeypatch.setattr("sys.argv", [
        "tiny-voca-zh-speak",
        "--text-file", str(tmp_path / "missing_file.txt"),
        "--text", "从回退文本合成语音测试。",
        "--output", str(out_missing_txt)
    ])
    main()
    assert out_missing_txt.exists() and out_missing_txt.stat().st_size > 1000

    # 4. Nested output directory creation
    out_nested = tmp_path / "deep" / "nested" / "dir" / "nested_out.wav"
    monkeypatch.setattr("sys.argv", [
        "tiny-voca-zh-speak",
        "--text", "创建深层目录测试。",
        "--output", str(out_nested)
    ])
    main()
    assert out_nested.exists() and out_nested.stat().st_size > 1000

    # 5. Reserved voice M2 raises descriptive not-yet-available ValueError
    monkeypatch.setattr("sys.argv", ["tiny-voca-zh-speak", "--voice", "M2"])
    with pytest.raises(ValueError, match="Voice 'M2' is not yet available in tiny-voca-zh"):
        main()

    # 6. Valid text-file synthesis with F2 persona and timbre-tilt override
    txt_file = tmp_path / "valid_prompt.txt"
    txt_file.write_text("成熟沉稳，明辨笃行；海纳百川，有容乃大。", encoding="utf-8")
    out_f2 = tmp_path / "f2_tilt.wav"
    monkeypatch.setattr("sys.argv", [
        "tiny-voca-zh-speak",
        "--text-file", str(txt_file),
        "--voice", "F2",
        "--timbre-tilt", "0.35",
        "--output", str(out_f2)
    ])
    main()
    assert out_f2.exists() and out_f2.stat().st_size > 1000

    # 7. Valid text-file synthesis with F3 persona and timbre-tilt override
    out_f3 = tmp_path / "f3_tilt.wav"
    monkeypatch.setattr("sys.argv", [
        "tiny-voca-zh-speak",
        "--text-file", str(txt_file),
        "--voice", "F3",
        "--timbre-tilt", "-0.52",
        "--output", str(out_f3)
    ])
    main()
    assert out_f3.exists() and out_f3.stat().st_size > 1000

def test_speak_details_pitch_linearity_and_hop_conservation():
    from tiny_voca_zh.infer import speak

    cfg = Config()
    model = TinyVocaZh(cfg).eval()

    sample_text = "测试音高线性偏移与帧数采样守恒。"
    w_base, p_base, d_base = speak(model, sample_text, voice="F1", pitch_shift=0.0, seed=777)
    w_shift, p_shift, d_shift = speak(model, sample_text, voice="F1", pitch_shift=0.5, seed=777)

    # 1. Details dict structure & duration conservation
    for d in (d_base, d_shift):
        assert "durations" in d
        assert "prosody" in d
        assert "pitch" in d
        assert "frame_mask" in d
        assert d["durations"].shape[1] == len(p_base.ids)
        assert d["pitch"].shape[1] == d["frame_mask"].shape[1]

    # Hop sample conservation
    total_samples = d_base["durations"].sum().item() * cfg.hop
    assert len(w_base) == total_samples
    assert len(w_shift) == total_samples

    # 2. Pitch shift exact linearity: pitch diff is identically 0.5 across all frames
    pitch_diff = d_shift["pitch"] - d_base["pitch"]
    assert torch.allclose(pitch_diff, torch.tensor(0.5), atol=1e-5)

    # 3. Timbre tilt override produces bounded waveforms under peak limit
    w_tilt_pos, _, _ = speak(model, sample_text, voice="F2", timbre_tilt=0.4, seed=777)
    w_tilt_neg, _, _ = speak(model, sample_text, voice="F3", timbre_tilt=-0.4, seed=777)
    assert w_tilt_pos.abs().max().item() <= 0.99001
    assert w_tilt_neg.abs().max().item() <= 0.99001


def test_finished_and_clause_splitting_boundary_invariants():
    from tiny_voca_zh.infer import finished, split_long_clause, sentences, speak
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.model import TinyVocaZh

    # 1. finished() whitespace and already-punctuated invariants
    assert finished("") == ""
    assert finished("   \n\t  ") == "   \n\t  "
    for punct in ("。", "！", "？", "；", "，", "……", "—", "!", "?", ";", ","):
        assert finished(f"句子结尾测试{punct}") == f"句子结尾测试{punct}"

    # 2. finished() quotes and bracket enclosures
    assert finished("“你好！”") == "“你好！”"
    assert finished("“你好”") == "“你好”。"
    assert finished("《红楼梦》") == "《红楼梦》。"
    assert finished("（测试说明）") == "（测试说明）。"
    assert finished("【重要通知】") == "【重要通知】。"
    assert finished("他说：“去吧。”") == "他说：“去吧。”"
    assert finished("他说：“去吧”") == "他说：“去吧”。"
    assert finished("汉语超轻量级语音合成系统") == "汉语超轻量级语音合成系统。"

    # 3. split_long_clause() single-character and bisection fallbacks
    assert split_long_clause("") == [""]
    assert split_long_clause("啊") == ["啊"]
    assert split_long_clause("一二三四五六") == ["一二三", "四五六"]
    assert split_long_clause("一二三四五") == ["一二", "三四五"]

    # 4. split_long_clause() delimiter clusters and varied punctuation
    assert split_long_clause("春，夏，秋，冬") == ["春，", "夏，", "秋，", "冬"]
    assert split_long_clause("春、、夏、、秋、、冬") == ["春、、", "夏、、", "秋、、", "冬"]
    assert split_long_clause("角色：御姐— Vivian") == ["角色：", "御姐—", "Vivian"]

    # 5. sentences() dialogue and consecutive punctuation runs
    dialogue = "他说：“天气真好。”她回答：“是的！”"
    assert sentences(dialogue) == ["他说：“天气真好。”", "她回答：“是的！”"]
    assert sentences("真的吗？？？太棒了！！！") == ["真的吗？？？", "太棒了！！！"]
    assert sentences("   \n\t  ") == []
    assert sentences("。！？……") == []

    # 6. End-to-end speak with quoted text across F2 and F3 personas
    cfg = Config()
    model = TinyVocaZh(cfg).eval()
    for v in ("F2", "F3"):
        wave, phonemes, details = speak(model, "他说：“决策务必谨慎！”", voice=v, seed=42)
        assert wave.ndim == 1 and wave.shape[0] > 0
        assert torch.isfinite(wave).all()
        assert wave.abs().max().item() <= 0.99001
        assert details["durations"].sum().item() * cfg.hop == len(wave)
def test_infer_limit_peak_and_speaker_resolution_fallbacks():
    import pytest
    from tiny_voca_zh.config import Config
    from tiny_voca_zh.infer import (
        limit_peak, resolve_voice_profile, _resolve_speaker
    )
    from tiny_voca_zh.model import TinyVocaZh

    # 1. limit_peak on empty, zero, unclipped, and clipping audio tensors
    empty_wave = torch.empty(0)
    assert limit_peak(empty_wave).numel() == 0

    zero_wave = torch.zeros(100)
    assert (limit_peak(zero_wave) == 0.0).all()

    sub_peak_wave = torch.tensor([0.2, -0.6, 0.4])
    assert torch.allclose(limit_peak(sub_peak_wave, peak=0.99), sub_peak_wave)

    clipping_wave = torch.tensor([0.2, -2.5, 1.8])
    limited = limit_peak(clipping_wave, peak=0.95)
    assert abs(limited.abs().max().item() - 0.95) < 1e-6

    # 2. _resolve_speaker fallback on 1-speaker model
    model_1spk = TinyVocaZh(Config(speakers=("F1",))).eval()
    assert _resolve_speaker(model_1spk, "F1") == 0
    assert _resolve_speaker(model_1spk, "M1") == 0
    assert _resolve_speaker(model_1spk, "F2") == 0
    assert _resolve_speaker(model_1spk, "F3") == 0

    # 4-speaker native model (includes F3): each voice maps to its native slot
    model_4spk = TinyVocaZh(Config(speakers=("F1", "M1", "F2", "F3"))).eval()
    assert _resolve_speaker(model_4spk, "F1") == 0
    assert _resolve_speaker(model_4spk, "M1") == 1
    assert _resolve_speaker(model_4spk, "F2") == 2
    assert _resolve_speaker(model_4spk, "F3") == 3
    # 3. resolve_voice_profile exception messages for reserved and unknown voices
    with pytest.raises(ValueError, match="not yet available in tiny-voca-zh"):
        resolve_voice_profile("M2")

    with pytest.raises(ValueError, match="Unknown voice 'UNKNOWN_VOICE_TEST'"):
        resolve_voice_profile("UNKNOWN_VOICE_TEST")


def test_speak_stream_mixed_unpronounceable_filtering_and_sentence_invariants():
    import pytest
    from tiny_voca_zh.infer import speak_stream, speak_text, sentences
    from tiny_voca_zh.text import NothingToPronounce

    cfg = Config(max_tokens=64)
    model = TinyVocaZh(cfg).eval()

    # 1. Mixed sentence stream: valid sentences interspersed with unpronounceable text
    mixed_text = "第一句话。Привет。第二句话！   ***   第三句话？"
    raw_sents = sentences(mixed_text)
    assert len(raw_sents) == 4

    # Verify across all 4 personas: F1, M1, F2 (御姐), F3 (少女)
    for v in ("F1", "M1", "F2", "F3"):
        chunks = list(speak_stream(model, mixed_text, voice=v, seed=42))
        assert len(chunks) == 3, f"Expected 3 valid chunks for voice {v}, got {len(chunks)}"

        for i, (wave, phonemes, details) in enumerate(chunks):
            assert wave.ndim == 1 and wave.shape[0] > 0
            assert torch.isfinite(wave).all()
            assert wave.abs().max().item() <= 0.99001
            assert "durations" in details
            assert details["durations"].sum().item() * cfg.hop == len(wave)

        # Exact seed determinism
        chunks_repeat = list(speak_stream(model, mixed_text, voice=v, seed=42))
        for (w1, _, _), (w2, _, _) in zip(chunks, chunks_repeat):
            assert torch.equal(w1, w2), f"Seed determinism failed for voice {v}"

        # Joined speak_text equivalence
        joined_wave, utts = speak_text(model, mixed_text, voice=v, seed=42)
        assert len(utts) == 3
        cat_wave = torch.cat([w for w, _, _ in chunks], dim=-1)
        assert torch.allclose(joined_wave, cat_wave, atol=1e-5)

    # 2. Text containing only unsupported foreign/alphanumeric scripts that fail phonemization
    foreign_only = "Привет。Здравствуйте。"
    assert len(sentences(foreign_only)) == 2
    with pytest.raises(NothingToPronounce, match="no pronounceable audio produced"):
        list(speak_stream(model, foreign_only))
    with pytest.raises(NothingToPronounce, match="no pronounceable audio produced"):
        speak_text(model, foreign_only)

    # 3. Text with whitespace and punctuation only
    punct_only = "   ？？？ ！！！ ……   "
    assert sentences(punct_only) == []
    with pytest.raises(NothingToPronounce, match="no readable Chinese content"):
        list(speak_stream(model, punct_only))
    with pytest.raises(NothingToPronounce, match="no readable Chinese content"):
        speak_text(model, punct_only)

    # 4. Peak limiting in speak_stream
    chunks_capped = list(speak_stream(model, mixed_text, voice="F3", peak=0.08))
    for w, _, _ in chunks_capped:
        assert w.abs().max().item() <= 0.08001
def test_load_model_direct_api_and_fallbacks(tmp_path):
    import pytest
    from tiny_voca_zh.infer import load_model, speak
    from tiny_voca_zh.text import frontend_fingerprint

    # 1. Non-existent checkpoint path raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_model(tmp_path / "non_existent_weights.pt")

    cfg = Config()
    model = TinyVocaZh(cfg).eval()

    # 2. Bare state_dict checkpoint loading (without outer wrapper dict)
    bare_path = tmp_path / "bare_weights.pt"
    torch.save(model.state_dict(), bare_path)
    loaded_bare = load_model(bare_path)
    assert isinstance(loaded_bare, TinyVocaZh)
    w_bare, _, _ = speak(loaded_bare, "测试纯状态字典加载。", voice="F1", seed=123)
    assert len(w_bare) > 0 and w_bare.abs().max().item() <= 0.99001

    # 3. Valid checkpoint with frontend fingerprint verification
    valid_path = tmp_path / "valid_bundle.pt"
    torch.save({
        "model": model.state_dict(),
        "config": {"speakers": ("F1", "M1", "F2", "F3")},
        "frontend": {"fingerprint": frontend_fingerprint()}
    }, valid_path)
    loaded_valid = load_model(valid_path, check_frontend=True)
    assert loaded_valid.config.speakers == ("F1", "M1", "F2", "F3")

    # 4. Mismatched frontend fingerprint raises ValueError when check_frontend=True
    mismatched_path = tmp_path / "mismatched_bundle.pt"
    torch.save({
        "model": model.state_dict(),
        "frontend": {"fingerprint": "artificially_incompatible_fingerprint_hash"}
    }, mismatched_path)
    with pytest.raises(ValueError, match="Frontend fingerprint mismatch"):
        load_model(mismatched_path, check_frontend=True)

    # Bypass check when check_frontend=False
    loaded_bypassed = load_model(mismatched_path, check_frontend=False)
    assert isinstance(loaded_bypassed, TinyVocaZh)

    # 5. Incompatible / extraneous state keys trigger strict loading failure and filtered fallback
    noisy_path = tmp_path / "noisy_bundle.pt"
    noisy_state = {k: v.clone() for k, v in model.state_dict().items()}
    noisy_state["extraneous_unknown_layer.weight"] = torch.randn(8, 8)
    noisy_state["text_embed.weight"] = torch.randn(1, 1)  # shape mismatch
    torch.save({"model": noisy_state}, noisy_path)

    loaded_filtered = load_model(noisy_path)
    assert isinstance(loaded_filtered, TinyVocaZh)
    w_filt, _, _ = speak(loaded_filtered, "测试过滤状态字典加载。", voice="F2", seed=456)
    assert len(w_filt) > 0 and w_filt.abs().max().item() <= 0.99001


def test_native_four_voice_routing_and_trained_speakers_metadata(tmp_path):
    import pytest
    from tiny_voca_zh.infer import load_model, resolve_voice_profile, voice_profiles_for_model, _resolve_speaker, speak
    from tiny_voca_zh.train import export_model

    # 1. 5-slot native model (F1, M1, F2, M2, F3) skips unused M2 slot for F3
    m5 = TinyVocaZh(Config(speakers=("F1", "M1", "F2", "M2", "F3"))).eval()
    assert _resolve_speaker(m5, "F1") == 0
    assert _resolve_speaker(m5, "M1") == 1
    assert _resolve_speaker(m5, "F2") == 2
    assert _resolve_speaker(m5, "御姐音") == 2
    assert _resolve_speaker(m5, "F3") == 4
    assert _resolve_speaker(m5, "少女音") == 4
    with pytest.raises(ValueError, match="not yet available"):
        _resolve_speaker(m5, "M2")

    for v in ("F1", "M1", "F2", "F3"):
        prof = resolve_voice_profile(v, model=m5)
        assert prof["speaker_slot"] == v
        assert prof["speed"] == 1.0
        assert prof["pitch_shift"] == 0.0
        assert prof["pitch_range"] == 1.0
        assert prof["timbre_tilt"] == 0.0

    # Confirm speak() routes F2/F3 to distinct native slots without applying legacy pitch shift
    w_f1, _, d_f1 = speak(m5, "测试原生音色路由。", voice="F1", seed=11)
    w_f2, _, d_f2 = speak(m5, "测试原生音色路由。", voice="F2", seed=11)
    w_f3, _, d_f3 = speak(m5, "测试原生音色路由。", voice="F3", seed=11)
    assert torch.isfinite(w_f1).all() and torch.isfinite(w_f2).all() and torch.isfinite(w_f3).all()
    assert not torch.equal(w_f1, w_f2) and not torch.equal(w_f1, w_f3)
    assert torch.allclose(d_f2["pitch"], d_f2["prosody"][..., 0], atol=1e-5)
    assert torch.allclose(d_f3["pitch"], d_f3["prosody"][..., 0], atol=1e-5)

    # 2. Explicit partial trained_speakers metadata persisted in checkpoint
    ckpt_partial = tmp_path / "partial_trained.pt"
    export_model(
        m5,
        ckpt_partial,
        step=123,
        trained_speakers=("F1", "M1", "F2"),
        voice_samples={"F1": 100, "M1": 100, "F2": 100, "M2": 0, "F3": 0},
    )
    loaded = load_model(ckpt_partial, device="cpu", check_frontend=False)
    assert loaded.trained_speakers == ("F1", "M1", "F2")
    assert loaded.voice_samples["F2"] == 100
    assert _resolve_speaker(loaded, "F2") == 2
    assert resolve_voice_profile("F2", model=loaded)["timbre_tilt"] == 0.0
    # Untrained F3 falls back to legacy DSP profile on F1 slot
    assert _resolve_speaker(loaded, "F3") == 0
    prof_f3 = resolve_voice_profile("F3", model=loaded)
    assert prof_f3["speaker_slot"] == "F1"
    assert abs(prof_f3["pitch_shift"] - 0.1165) < 1e-4
    assert abs(prof_f3["timbre_tilt"] - (-0.52)) < 1e-4
    all_profs = voice_profiles_for_model(loaded)
    assert all_profs["F2"]["speaker_slot"] == "F2"
    assert all_profs["F3"]["speaker_slot"] == "F1"
