"""Quick demonstration of synthetic training loop and checkpoint export for tiny-voca-zh."""

import argparse
import os
from pathlib import Path
import torch
from tiny_voca_zh.config import Config
from tiny_voca_zh.data import collate
from tiny_voca_zh.losses import Discriminators
from tiny_voca_zh.infer import VOICE_ALIASES
from tiny_voca_zh.text import phonemize
from tiny_voca_zh.train import TrainingSystem, export_model


def make_dummy_batch(cfg: Config, texts, speaker_id=None):
    items = []
    for idx, t in enumerate(texts):
        spk = idx % len(cfg.speakers) if speaker_id is None else (speaker_id[idx] if isinstance(speaker_id, list) else speaker_id)
        p = phonemize(t)
        # Allocate dummy 4 frames per token
        durations = [4] * len(p)
        total_frames = sum(durations)
        total_samples = total_frames * cfg.hop

        items.append({
            "tokens": torch.tensor(p.ids, dtype=torch.long),
            "tones": torch.tensor(p.tones, dtype=torch.long),
            "durations": torch.tensor(durations, dtype=torch.long),
            "speaker": spk,
            "wave": torch.randn(total_samples),
            "mel": torch.randn(total_frames, cfg.n_mels),
            "prosody": torch.stack((
                torch.full((total_frames,), 0.0),
                torch.ones(total_frames),
                torch.full((total_frames,), 0.0)
            ), dim=-1),
            "pitch_trusted": torch.ones(total_frames),
        })
    return collate(items)


def main():
    parser = argparse.ArgumentParser(description="Quick demonstration of synthetic training loop and checkpoint export")
    parser.add_argument("--steps", type=int, default=5, help="Number of training steps")
    parser.add_argument("--output", type=Path, default=Path("weights/demo_checkpoint.pt"), help="Output checkpoint path")
    parser.add_argument("--voices", type=str, default=None, help="Comma-separated speaker names, e.g. F1,M1,F2,F3")
    parser.add_argument("--device", type=str, default=None, help="Device to run on (cuda, mps, cpu)")
    args = parser.parse_args()

    if args.voices:
        raw_speakers = [v.strip() for v in args.voices.split(",") if v.strip()]
        speakers = tuple(VOICE_ALIASES.get(v.upper(), v.upper()) for v in raw_speakers)
    else:
        speakers = ("F1", "M1", "F2", "F3")
    cfg = Config(speakers=speakers)
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Running quick training demo on {device} with speakers {cfg.speakers}...")

    system = TrainingSystem(cfg).to(device)
    critics = Discriminators().to(device)

    optimizer = torch.optim.AdamW(system.parameters(), lr=1e-3)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=1e-3)

    texts = [
        "你好，欢迎使用 tiny-voca-zh！",
        "超轻量级汉语语音合成模型。",
        "这是一个完全开源的中文端到端语音项目。",
        "支持成熟御姐音与清脆少女音多发音人。"
    ]

    batch = make_dummy_batch(cfg, texts).copy()
    for k in batch:
        if isinstance(batch[k], torch.Tensor):
            batch[k] = batch[k].to(device)

    print(f"Running {args.steps} training steps...")
    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        loss, terms, aux = system.objective(batch, teacher_probability=1.0)
        loss.backward()
        optimizer.step()
        print(f"Step {step}: Total Loss = {loss.item():.4f}, Duration Loss = {terms['duration'].item():.4f}, Spectral Loss = {terms['mel'].item():.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_model(system.model, args.output, step=args.steps)
    print(f"Exported demo checkpoint to {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")

if __name__ == "__main__":
    main()
