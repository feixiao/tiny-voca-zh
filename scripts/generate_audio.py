"""Command-line audio generator for tiny-voca-zh."""

import argparse
from pathlib import Path
import soundfile as sf
import torch

from tiny_voca_zh.config import Config
from tiny_voca_zh.infer import load_model, speak_text, AVAILABLE_VOICES
from tiny_voca_zh.model import TinyVocaZh


def main():
    parser = argparse.ArgumentParser(description="Generate audio with tiny-voca-zh")
    parser.add_argument("--text", type=str, required=True, help="Text to speak")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("output.wav"))
    parser.add_argument("--voice", type=str, default="F1", choices=list(AVAILABLE_VOICES))
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch-shift", type=float, default=0.0)
    parser.add_argument("--pitch-range", type=float, default=1.0)
    args = parser.parse_args()

    cfg = Config()
    if args.checkpoint and args.checkpoint.exists():
        model = load_model(args.checkpoint, "cpu", check_frontend=False)
    else:
        model = TinyVocaZh(cfg).eval()

    wave, _ = speak_text(
        model, args.text, voice=args.voice,
        speed=args.speed, pitch_shift=args.pitch_shift, pitch_range=args.pitch_range
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), wave.numpy(), cfg.sample_rate)
    print(f"Generated {args.output} ({len(wave)/cfg.sample_rate:.2f}s, {cfg.sample_rate}Hz)")


if __name__ == "__main__":
    main()
