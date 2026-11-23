"""Command-line audio generator for tiny-voca-zh."""

import argparse
from pathlib import Path
import soundfile as sf
import torch

from tiny_voca_zh.config import Config
from tiny_voca_zh.infer import DEFAULT_WEIGHTS, load_model, speak_text, AVAILABLE_VOICES
from tiny_voca_zh.model import TinyVocaZh


def main():
    parser = argparse.ArgumentParser(description="Generate audio with tiny-voca-zh")
    parser.add_argument("--text", type=str, default=None, help="Text to speak")
    parser.add_argument("--text-file", type=Path, default=None, help="Path to text file containing text to speak")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("output.wav"))
    parser.add_argument(
        "--voice",
        type=str,
        default="F1",
        help="Voice persona or alias: F1 (标准女声), M1 (标准男声), F2 (成熟御姐音), F3 (清脆少女音). Default: F1."
    )
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch-shift", type=float, default=0.0)
    parser.add_argument("--pitch-range", type=float, default=1.0)
    parser.add_argument("--timbre-tilt", type=float, default=None, help="Spectral tilt override (-1.0 to 1.0)")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (cpu, cuda, mps)")
    parser.add_argument("--peak", type=float, default=0.99, help="Peak limiter threshold (default: 0.99)")
    args = parser.parse_args()
    if args.text_file and args.text_file.exists():
        text = args.text_file.read_text(encoding="utf-8").strip()
    elif args.text is not None:
        text = args.text
    else:
        parser.error("either --text or --text-file must be provided")

    if args.device == "cpu" and torch.get_num_threads() > 2:
        torch.set_num_threads(1)
    ckpt_path = args.checkpoint or DEFAULT_WEIGHTS
    if ckpt_path and ckpt_path.exists():
        model = load_model(ckpt_path, device=args.device, check_frontend=False)
    else:
        model = TinyVocaZh(Config()).to(args.device).eval()

    wave, _ = speak_text(
        model, text, voice=args.voice,
        speed=args.speed, pitch_shift=args.pitch_shift, pitch_range=args.pitch_range,
        timbre_tilt=args.timbre_tilt, peak=args.peak
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sr = model.config.sample_rate
    sf.write(str(args.output), wave.cpu().numpy(), sr)
    print(f"Generated {args.output} ({len(wave)/sr:.2f}s, {sr}Hz)")


if __name__ == "__main__":
    main()
