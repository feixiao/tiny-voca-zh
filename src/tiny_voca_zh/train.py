"""From-scratch training for tiny-voca-zh on validated Chinese acoustic features and durations."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F

from .config import CHECKPOINT_FORMAT, Config
from .data import AnnotatedDataset, BucketSampler, collate
from .losses import Discriminators, SpectralLoss, discriminator_loss, generator_gan_loss, masked_mean
from .model import TinyVocaZh
from .text import frontend_fingerprint, frontend_identity

WEIGHTS = {
    "duration": 1.0,
    "pause": 1.0,
    "pitch": 2.0,
    "pitch_spread": 2.0,
    "voicing": 1.0,
    "energy": 1.0,
    "mel_head": 2.0,
    "stft": 2.0,
    "mel": 10.0,
}
SEMITONES = 12 / math.log(2)


def masked_std(value, mask):
    count = mask.sum(1).clamp_min(1)
    mean = (value * mask).sum(1) / count
    return (((value - mean[:, None]).square() * mask).sum(1) / count + 1e-8).sqrt()


class TrainingSystem(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.model = TinyVocaZh(config)
        self.mel_head = nn.Linear(config.channels, config.n_mels)
        self.spectral = SpectralLoss(config.sample_rate)

    def objective(self, batch, teacher_probability, weights=WEIGHTS, random_phase=True):
        m, c = self.model, self.model.config
        hidden, token_mask = m.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["speakers"])
        output = m.duration(hidden, token_mask).float()

        present = batch["durations"] > 0
        duration = masked_mean((output[..., 0] - torch.log1p(batch["durations"].float())).square(), token_mask & present)
        pausable = token_mask & ~m.phone_tokens[batch["tokens"]]
        pause = masked_mean(F.binary_cross_entropy_with_logits(output[..., 1], present.float(), reduction="none"), pausable)

        frames, frame_mask, lengths = m.expand(hidden, batch["durations"], token_mask, batch["speakers"])
        prosody_hidden, prediction = m.predict_prosody(frames, frame_mask)
        prediction, target = prediction.float(), batch["prosody"]
        trusted = batch["pitch_trusted"]

        pitch = masked_mean((prediction[..., 0] - target[..., 0]).abs(), frame_mask * (trusted + 0.1 * (1 - trusted)))
        sung = frame_mask * target[..., 1] * trusted
        enough = (sung.sum(1) >= 10).float()
        predicted_spread = masked_std(prediction[..., 0], sung)
        recorded_spread = masked_std(target[..., 0], sung)
        pitch_spread = masked_mean((predicted_spread - recorded_spread).abs(), enough)

        voicing = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"), frame_mask)
        energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)

        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
        condition = torch.where(teacher[:, None, None], target, m.hard_prosody(prediction.detach()))
        acoustic = m.decode(prosody_hidden, condition.to(prosody_hidden.dtype), frame_mask)

        mel_target = (batch["mel"] - c.mel_mean) / c.mel_scale
        mel_head = masked_mean((self.mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)

        phase = 2 * math.pi * torch.rand(len(lengths), device=lengths.device) if random_phase else None
        wave = m.vocoder(acoustic, m.frequency(target[..., 0]), lengths, phase=phase)
        stft, mel = self.spectral(wave, batch["wave"], lengths * c.hop)

        terms = dict(
            duration=duration, pause=pause, pitch=pitch, pitch_spread=pitch_spread,
            voicing=voicing, energy=energy, mel_head=mel_head, stft=stft, mel=mel
        )
        loss = sum(weights[name] * value for name, value in terms.items())

        with torch.no_grad():
            voiced = sung
            predicted = m.predict_durations(hidden, token_mask, batch["tokens"])
            predicted_frames = predicted.sum(1)
            pause_frames = (batch["durations"] * pausable).sum().clamp_min(1)
            terms.update(
                base_loss=loss.detach(),
                teacher_fraction=teacher.float().mean(),
                pitch_error_semitones=SEMITONES * masked_mean((prediction[..., 0] - target[..., 0]).abs(), voiced),
                pitch_spread_ratio=masked_mean(predicted_spread / recorded_spread.clamp_min(1e-3), enough),
                voicing_accuracy=masked_mean(((prediction[..., 1] > 0) == target[..., 1].bool()).float(), frame_mask),
                pause_accuracy=masked_mean(((output[..., 1] > 0) == present).float(), pausable),
                pause_length_ratio=(predicted * pausable).sum() / pause_frames,
                duration_length_ratio=(predicted_frames / lengths).mean(),
                duration_length_error=((predicted_frames - lengths).abs() / lengths).mean()
            )
        return loss, terms, {"wave": wave, "reconstruction": weights["stft"] * stft + weights["mel"] * mel}


def crops(fake, real, lengths, size, count):
    size = min(size, int(lengths.min()))
    start = (torch.rand(len(lengths), count, device=fake.device) * (lengths[:, None] - size + 1)).long()
    index = (start[..., None] + torch.arange(size, device=fake.device)).flatten(1)
    return fake.gather(1, index).view(-1, size), real.gather(1, index).view(-1, size), index


def learning_rate(step, base, warmup, half_life, start=0):
    return base * min(1.0, (step - start + 1) / max(warmup, 1)) * 0.5 ** (step / half_life)


def teacher_probability(step, hold, ramp, final):
    return 1.0 if step < hold else max(final, 1.0 - (1.0 - final) * (step - hold) / max(ramp, 1))


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def export_model(model, path, step, annotation=None):
    atomic_save({
        "format_version": CHECKPOINT_FORMAT,
        "config": model.config.to_dict(),
        "step": step,
        "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()},
        "annotation": annotation,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}
    }, path)


def main():
    parser = argparse.ArgumentParser(description="Train tiny-voca-zh")
    parser.add_argument("--train", type=Path, required=True, help="Path to train.jsonl annotations")
    parser.add_argument("--validation", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("runs/default"))
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--gan-start", type=int, default=8000)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    system = TrainingSystem(cfg).to(args.device)
    critics = Discriminators().to(args.device)
    print(f"Initialized training system on {args.device} for {args.steps} steps.")


if __name__ == "__main__":
    main()
