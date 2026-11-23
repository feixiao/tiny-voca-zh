#!/usr/bin/env python3
"""Design and audition voice candidate audio for tiny-voca-zh.

Generates audition samples across candidate parameters (pitch shift, timbre tilt, speed)
for mature female (御姐音 F2) and young girl (少女音 F3) personas to evaluate timbre separation
and freeze reference audio files.
"""

import argparse
import json
from pathlib import Path
import soundfile as sf
import torch

from tiny_voca_zh.config import Config
from tiny_voca_zh.infer import DEFAULT_WEIGHTS, load_model, speak_text, VOICE_PROFILES, VOICE_ALIASES
from tiny_voca_zh.model import TinyVocaZh

AUDITION_SCRIPTS = {
    "F2": [
        "成熟沉稳，明辨笃行；海纳百川，有容乃大；壁立千仞，无欲则刚。",
        "今天下午两点半的跨国管理层会议，请大家准时参加并做好汇报准备。",
    ],
    "F3": [
        "你好呀！我是灵动可爱的少女音，今天一起开开心心地出发去郊游吧！",
        "快看天空中有一道彩虹，颜色真漂亮，我们去前面的草地上吹泡泡好不好？",
    ],
    "F1": [
        "你好，欢迎使用汉语超轻量级语音合成系统。",
    ],
    "M1": [
        "早上好，这里是标准男声角色音，发音扎实自然。",
    ],
}

CANDIDATE_VARIATIONS = {
    "F2": [
        {"id": "f2_balanced", "desc": "标准御姐音 (均衡胸腔共鸣)", "pitch_shift": -0.3036, "timbre_tilt": 0.35, "speed": 0.985, "pitch_range": 0.95},
        {"id": "f2_deep", "desc": "深沉磁性御姐音 (大倾斜强共鸣)", "pitch_shift": -0.3500, "timbre_tilt": 0.50, "speed": 0.960, "pitch_range": 0.90},
        {"id": "f2_crisp", "desc": "明快干练御姐音 (微低音适度共鸣)", "pitch_shift": -0.2500, "timbre_tilt": 0.20, "speed": 1.000, "pitch_range": 0.98},
    ],
    "F3": [
        {"id": "f3_balanced", "desc": "标准少女音 (清脆微快轻灵)", "pitch_shift": 0.1165, "timbre_tilt": -0.52, "speed": 1.030, "pitch_range": 1.20},
        {"id": "f3_sweet", "desc": "甜美高幼少女音 (高音调明亮头腔)", "pitch_shift": 0.1800, "timbre_tilt": -0.65, "speed": 1.050, "pitch_range": 1.25},
        {"id": "f3_gentle", "desc": "温柔邻家少女音 (适度高调柔和)", "pitch_shift": 0.0800, "timbre_tilt": -0.35, "speed": 1.000, "pitch_range": 1.15},
    ],
}


def generate_voice_candidates(
    model: TinyVocaZh,
    output_dir: Path,
    target_voices: list[str],
    freeze_dir: Path | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    cfg = model.config

    for voice in target_voices:
        variations = CANDIDATE_VARIATIONS.get(voice)
        if not variations:
            base_profile = VOICE_PROFILES.get(voice, {})
            variations = [{
                "id": f"{voice.lower()}_default",
                "desc": base_profile.get("name", voice),
                "pitch_shift": base_profile.get("pitch_shift", 0.0),
                "timbre_tilt": base_profile.get("timbre_tilt", 0.0),
                "speed": base_profile.get("speed", 1.0),
                "pitch_range": base_profile.get("pitch_range", 1.0),
            }]
        scripts = AUDITION_SCRIPTS.get(voice, AUDITION_SCRIPTS["F1"])

        for var in variations:
            for s_idx, text in enumerate(scripts):
                filename = f"{var['id']}_sent{s_idx + 1}.wav"
                out_path = output_dir / filename
                wave, _ = speak_text(
                    model,
                    text,
                    voice=voice,
                    speed=var["speed"],
                    pitch_shift=var["pitch_shift"],
                    pitch_range=var["pitch_range"],
                    timbre_tilt=var["timbre_tilt"],
                )
                sf.write(str(out_path), wave.numpy(), cfg.sample_rate)

                records.append({
                    "voice": voice,
                    "candidate_id": var["id"],
                    "description": var["desc"],
                    "sentence_index": s_idx + 1,
                    "text": text,
                    "filename": filename,
                    "duration_s": round(len(wave) / cfg.sample_rate, 3),
                    "parameters": {
                        "speed": var["speed"],
                        "pitch_shift": var["pitch_shift"],
                        "pitch_range": var["pitch_range"],
                        "timbre_tilt": var["timbre_tilt"],
                    },
                })

    meta = {
        "total_candidates": len(records),
        "voices": target_voices,
        "sample_rate": cfg.sample_rate,
        "candidates": records,
    }
    (output_dir / "candidates.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if freeze_dir is not None:
        freeze_dir.mkdir(parents=True, exist_ok=True)
        # Freeze top primary reference files
        f2_file = output_dir / "f2_balanced_sent1.wav"
        if f2_file.exists():
            data, sr = sf.read(str(f2_file))
            sf.write(str(freeze_dir / "yujie_ref.wav"), data, sr)
        f3_file = output_dir / "f3_balanced_sent1.wav"
        if f3_file.exists():
            data, sr = sf.read(str(f3_file))
            sf.write(str(freeze_dir / "shaonv_ref.wav"), data, sr)
        f1_file = output_dir / "f1_default_sent1.wav"
        if f1_file.exists():
            data, sr = sf.read(str(f1_file))
            sf.write(str(freeze_dir / "serena_ref.wav"), data, sr)
        m1_file = output_dir / "m1_default_sent1.wav"
        if m1_file.exists():
            data, sr = sf.read(str(m1_file))
            sf.write(str(freeze_dir / "uncle_fu_ref.wav"), data, sr)
    return meta


def main():
    parser = argparse.ArgumentParser(description="Design voice candidate audio for tiny-voca-zh")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Model checkpoint path")
    parser.add_argument("--output-dir", type=Path, default=Path("data/references/candidates"), help="Output directory")
    parser.add_argument("--voices", type=str, default="F2,F3", help="Comma-separated voices (e.g. F2,F3 or F1,M1,F2,F3)")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (cpu, mps, cuda)")
    parser.add_argument("--freeze-references", type=Path, default=None, help="Directory to freeze primary reference WAVs")
    args = parser.parse_args()
    cfg = Config()
    if args.checkpoint and args.checkpoint.exists():
        model = load_model(args.checkpoint, device=args.device, check_frontend=False)
    elif DEFAULT_WEIGHTS.exists():
        model = load_model(DEFAULT_WEIGHTS, device=args.device, check_frontend=False)
    else:
        model = TinyVocaZh(cfg).to(args.device).eval()

    target_voices = [VOICE_ALIASES.get(v.strip().upper(), v.strip().upper()) for v in args.voices.split(",") if v.strip()]
    meta = generate_voice_candidates(model, args.output_dir, target_voices, freeze_dir=args.freeze_references)
    print(f"Generated {meta['total_candidates']} candidate audition samples in {args.output_dir}")


if __name__ == "__main__":
    main()
