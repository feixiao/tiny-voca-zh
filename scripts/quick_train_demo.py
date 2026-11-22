"""Quick demonstration of synthetic training loop and checkpoint export for tiny-voca-zh."""

import os
from pathlib import Path
import torch

from tiny_voca_zh.config import Config
from tiny_voca_zh.data import collate
from tiny_voca_zh.losses import Discriminators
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
    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running quick training demo on {device}...")

    system = TrainingSystem(cfg).to(device)
    critics = Discriminators().to(device)

    optimizer = torch.optim.AdamW(system.parameters(), lr=1e-3)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=1e-3)

    texts = [
        "你好，欢迎使用 tiny-voca-zh！",
        "超轻量级汉语语音合成模型。",
        "这是一个完全开源的中文端到端语音项目。"
    ]

    batch = make_dummy_batch(cfg, texts).copy()
    for k in batch:
        if isinstance(batch[k], torch.Tensor):
            batch[k] = batch[k].to(device)

    print("Running 5 training steps...")
    for step in range(1, 6):
        optimizer.zero_grad()
        loss, terms, aux = system.objective(batch, teacher_probability=1.0)
        loss.backward()
        optimizer.step()
        print(f"Step {step}: Total Loss = {loss.item():.4f}, Duration Loss = {terms['duration'].item():.4f}, Spectral Loss = {terms['mel'].item():.4f}")

    out_ckpt = Path("weights/demo_checkpoint.pt")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    export_model(system.model, out_ckpt, step=5)
    print(f"Exported demo checkpoint to {out_ckpt} ({out_ckpt.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
