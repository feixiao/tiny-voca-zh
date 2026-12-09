"""From-scratch training for tiny-voca-zh on validated Chinese acoustic features and durations."""

import argparse
from collections import Counter, defaultdict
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
from .infer import AVAILABLE_VOICES
from .losses import Discriminators, SpectralLoss, discriminator_loss, generator_gan_loss, masked_mean
from .model import TinyVocaZh
from .text import frontend_fingerprint, frontend_identity
from .warm_start import load_legacy_warm_start, set_vocoder_trainable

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
        predicted_condition = m.hard_prosody(prediction.detach())
        condition = torch.where(teacher[:, None, None], target, predicted_condition)
        acoustic = m.decode(prosody_hidden, condition.to(prosody_hidden.dtype), frame_mask)

        mel_target = (batch["mel"] - c.mel_mean) / c.mel_scale
        mel_head = masked_mean((self.mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)

        phase = 2 * math.pi * torch.rand(len(lengths), device=lengths.device) if random_phase else None
        wave = m.vocoder(acoustic, m.frequency(target[..., 0]), lengths, phase=phase, voiced=condition[..., 1])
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


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def export_model(model, path, step, annotation=None, trained_speakers=None, voice_samples=None):
    payload = {
        "format_version": CHECKPOINT_FORMAT,
        "config": model.config.to_dict(),
        "step": step,
        "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()},
        "annotation": annotation,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if trained_speakers is not None:
        payload["trained_speakers"] = list(trained_speakers)
    if voice_samples is not None:
        payload["voice_samples"] = {str(k): int(v) for k, v in voice_samples.items()}
    atomic_save(payload, path)


VALIDATION_SENTENCES = (
    ("F1", "你好，欢迎使用汉语超轻量级语音合成系统。"),
    ("M1", "今天天气真好，我们一起去公园散步吧。"),
    ("F2", "海纳百川，有容乃大；壁立千仞，无欲则刚。"),
    ("F3", "春江潮水连海平，海上明月共潮生。"),
)


@torch.no_grad()
def evaluate_validation(system, val_dataset, device, max_batches=20):
    system.eval()
    sampler = BucketSampler(
        val_dataset.lengths,
        frame_budget=1200,
        max_batch=16,
        seed=42,
        speakers=getattr(val_dataset, "speakers", None)
    )
    val_terms = defaultdict(float)
    count = 0
    total_batches = min(max_batches, max(1, len(val_dataset) // 8))
    for _ in range(total_batches):
        indices = sampler.next()
        batch = collate([val_dataset[i] for i in indices], device=device)
        loss, terms, _ = system.objective(batch, teacher_probability=0.0)
        for k, v in terms.items():
            if isinstance(v, torch.Tensor):
                val_terms[k] += v.item()
            elif isinstance(v, (int, float)):
                val_terms[k] += float(v)
        count += 1
    system.train()
    return {k: v / max(1, count) for k, v in val_terms.items()}


def generate_listening_samples(model, output_dir, step):
    samples_dir = Path(output_dir) / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    from .infer import speak
    import soundfile as sf
    for voice, text in VALIDATION_SENTENCES:
        try:
            was_training = model.training
            model.eval()
            wave, _, _ = speak(model, text, voice=voice)
            if was_training:
                model.train()
            sample_path = samples_dir / f"step_{step:06d}_{voice}.wav"
            sf.write(str(sample_path), wave.numpy(), model.config.sample_rate)
        except Exception as e:
            print(f"[WARNING] Listening sample generation failed for {voice}: {e}")
def main():
    parser = argparse.ArgumentParser(description="Train tiny-voca-zh")
    parser.add_argument("--train", type=Path, required=True, help="Path to train.jsonl annotations")
    parser.add_argument("--validation", type=Path, default=None, help="Path to validation.jsonl annotations")
    parser.add_argument("--output", type=Path, default=Path("runs/default"), help="Output run directory")
    parser.add_argument("--steps", type=int, default=104000, help="Total training steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Base learning rate")
    parser.add_argument("--warmup", type=int, default=1000, help="Warmup steps")
    parser.add_argument("--half-life", type=int, default=50000, help="Learning rate half-life steps")
    parser.add_argument("--gan-start", type=int, default=8000, help="Step to start GAN training")
    parser.add_argument("--gan-ratio", type=float, default=0.5, help="Target GAN-to-reconstruction gradient ratio")
    parser.add_argument("--gan-warmup", type=int, default=2000, help="Steps to ramp GAN ratio from 0 to gan-ratio")
    parser.add_argument("--teacher-hold", type=int, default=8000, help="Steps holding teacher forcing at 1.0")
    parser.add_argument("--teacher-ramp", type=int, default=24000, help="Steps ramping down teacher forcing")
    parser.add_argument("--teacher-final", type=float, default=0.1, help="Final teacher forcing probability")
    parser.add_argument("--frame-budget", type=int, default=4800, help="Target max frames per batch")
    parser.add_argument("--max-batch", type=int, default=32, help="Max utterances per batch")
    parser.add_argument("--log-every", type=int, default=50, help="Log metrics interval")
    parser.add_argument("--save-every", type=int, default=5000, help="Checkpoint interval")
    parser.add_argument("--eval-every", type=int, default=1000, help="Validation eval and sample interval")
    parser.add_argument("--device", type=str, default="auto", help="Device: cuda, mps, cpu, or auto")
    parser.add_argument("--resume", type=Path, default=None, help="Path to a compatible current-format checkpoint")
    parser.add_argument("--fine-tune", action="store_true", help="Reset step counter to 1 for fine-tuning")
    parser.add_argument("--legacy-warm-start", type=Path, default=None, help="Legacy IPA checkpoint to transfer into the native Chinese frontend")
    parser.add_argument("--freeze-vocoder-steps", type=int, default=0, help="Freeze inherited SourceFilter vocoder for initial steps")
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    if args.resume and args.legacy_warm_start:
        parser.error("--resume and --legacy-warm-start are mutually exclusive")
    if args.freeze_vocoder_steps < 0:
        parser.error("--freeze-vocoder-steps must be non-negative")

    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    resume_ckpt = None
    cfg_speakers = Config().speakers
    if args.resume and args.resume.exists():
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if isinstance(resume_ckpt, dict) and isinstance(resume_ckpt.get("config"), dict) and "speakers" in resume_ckpt["config"]:
            cfg_speakers = tuple(resume_ckpt["config"]["speakers"])
    cfg = Config(speakers=cfg_speakers)

    print(f"=== Starting tiny-voca-zh Training ===")
    print(f"Device: {device}")
    print(f"Steps: {args.steps} (GAN activates at step {args.gan_start})")
    print(f"Output: {args.output.resolve()}")

    # Datasets
    train_dataset = AnnotatedDataset(args.train, cfg)
    extra_speakers = [s for s in dict.fromkeys(train_dataset.speakers) if s not in cfg.speakers]
    if extra_speakers:
        cfg = Config(speakers=tuple([*cfg.speakers, *extra_speakers]))
        train_dataset.config = cfg
    dataset_voice_counts = Counter(train_dataset.speakers)
    prev_trained = []
    if isinstance(resume_ckpt, dict) and isinstance(resume_ckpt.get("trained_speakers"), (list, tuple)):
        prev_trained = list(resume_ckpt["trained_speakers"])
    elif isinstance(resume_ckpt, dict) and "F3" in cfg.speakers:
        prev_trained = [s for s in cfg.speakers if s in AVAILABLE_VOICES]
    trained_speakers = tuple(dict.fromkeys([*prev_trained, *train_dataset.speakers]))
    voice_samples = {s: int(dataset_voice_counts.get(s, 0)) for s in cfg.speakers}
    print(f"Loaded training dataset: {len(train_dataset)} utterances (speakers={cfg.speakers}, trained={trained_speakers})")
    sampler = BucketSampler(
        train_dataset.lengths,
        frame_budget=args.frame_budget,
        max_batch=args.max_batch,
        seed=args.seed,
        speakers=getattr(train_dataset, "speakers", None)
    )

    val_dataset = None
    if args.validation and args.validation.exists():
        val_dataset = AnnotatedDataset(args.validation, cfg)
        print(f"Loaded validation dataset: {len(val_dataset)} utterances")

    # Models
    system = TrainingSystem(cfg).to(device)
    system.model.trained_speakers = trained_speakers
    system.model.voice_samples = voice_samples
    critics = Discriminators().to(device)
    start_step = 1
    if args.legacy_warm_start:
        report = load_legacy_warm_start(system.model, args.legacy_warm_start)
        print(
            f"[INFO] Legacy warm start loaded from {report.source}: "
            f"{report.copied_tensors} compatible tensors / {report.copied_parameters} parameters; "
            f"{report.token_rows} native token embeddings seeded from IPA."
        )
        if args.freeze_vocoder_steps:
            set_vocoder_trainable(system.model, False)
            print(f"[INFO] SourceFilter vocoder frozen through step {args.freeze_vocoder_steps}.")
    elif resume_ckpt is not None:
        print(f"[INFO] Loading checkpoint from {args.resume}")
        ckpt = resume_ckpt
        pretrained_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model_dict = system.model.state_dict()
        filtered = {}
        skipped = []
        for k, v in pretrained_dict.items():
            if k in model_dict and model_dict[k].shape == v.shape:
                filtered[k] = v
            else:
                skipped.append(k)
        if skipped:
            print(f"[INFO] Skipping {len(skipped)} shape-mismatched layers for fresh initialization: {skipped}")
        missing, unexpected = system.model.load_state_dict(filtered, strict=False)
        print(f"[INFO] Checkpoint loaded. Preserved {len(filtered)} layers ({sum(p.numel() for p in filtered.values())} params). Missing keys: {len(missing)}")
        if not args.fine_tune:
            start_step = ckpt.get("step", 0) + 1
            print(f"[INFO] Resuming training from step {start_step}")
        else:
            print(f"[INFO] Fine-tuning from pretrained checkpoint weights starting at step 1")
    optimizer = torch.optim.AdamW(system.parameters(), lr=args.lr, betas=(0.8, 0.99), eps=1e-8, weight_decay=1e-2)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=args.lr, betas=(0.8, 0.99), eps=1e-8, weight_decay=1e-2)

    log_path = args.output / "train_log.jsonl"
    val_log_path = args.output / "val_log.jsonl"
    best_val_loss = float("inf")
    resumed_critics = False
    if resume_ckpt is not None and not args.fine_tune:
        state_path = args.resume.parent / "training_state.pt"
        if state_path.exists():
            try:
                tstate = torch.load(state_path, map_location="cpu", weights_only=True)
                if isinstance(tstate, dict) and tstate.get("step") == resume_ckpt.get("step"):
                    critics.load_state_dict(tstate["critics"])
                    optimizer.load_state_dict(tstate["optimizer"])
                    critic_optimizer.load_state_dict(tstate["critic_optimizer"])
                    if "sampler" in tstate:
                        sampler.load_state(tstate["sampler"])
                    if isinstance(tstate.get("best_val_loss"), (int, float)):
                        best_val_loss = float(tstate["best_val_loss"])
                    resumed_critics = True
                    print(f"[INFO] Restored full training state (critics, optimizers, sampler) from {state_path}")
            except Exception as e:
                print(f"[WARNING] Could not restore training_state.pt ({e}); continuing with fresh optimizers/critics.")
        if best_val_loss == float("inf") and val_log_path.exists():
            for line in val_log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    val_loss = json.loads(line).get("base_loss")
                    if isinstance(val_loss, (int, float)) and val_loss < best_val_loss:
                        best_val_loss = float(val_loss)
                except Exception:
                    pass
            if best_val_loss < float("inf"):
                print(f"[INFO] Preserved prior best validation loss {best_val_loss:.4f} from {val_log_path}")

    gan_ramp_origin = start_step if (resume_ckpt is not None and not args.fine_tune and not resumed_critics and start_step > args.gan_start) else args.gan_start
    if gan_ramp_origin != args.gan_start:
        print(f"[INFO] Resuming past gan_start without saved critics; ramping GAN weight from step {gan_ramp_origin} over {args.gan_warmup} steps.")

    start_time = time.time()
    rolling_terms = defaultdict(float)
    rolling_count = 0
    print(f"Beginning training loop from step {start_step} to {args.steps}...")
    for step in range(start_step, args.steps + 1):
        step_lr = learning_rate(step, base=args.lr, warmup=args.warmup, half_life=args.half_life)
        for pg in optimizer.param_groups:
            pg["lr"] = step_lr
        for pg in critic_optimizer.param_groups:
            pg["lr"] = step_lr

        if args.legacy_warm_start and args.freeze_vocoder_steps and step == args.freeze_vocoder_steps + 1:
            set_vocoder_trainable(system.model, True)
            print(f"[INFO] SourceFilter vocoder unfrozen at step {step}.")

        tp = teacher_probability(step, hold=args.teacher_hold, ramp=args.teacher_ramp, final=args.teacher_final)

        # Batch
        indices = sampler.next()
        batch = collate([train_dataset[i] for i in indices], device=device)

        # Generator forward
        loss, terms, aux = system.objective(batch, teacher_probability=tp)

        # Phase 2: Adversarial GAN vs Phase 1: Pure Spectral
        if step >= args.gan_start:
            lengths_samples = batch["frame_lengths"] * cfg.hop
            min_len = int(lengths_samples.min().item())
            crop_sz = min(8192, min_len)
            fake_crops, real_crops, _ = crops(aux["wave"], batch["wave"], lengths_samples, size=crop_sz, count=2)

            # Discriminator step
            real_critics = critics(real_crops)
            fake_critics = critics(fake_crops.detach())
            d_loss = discriminator_loss(real_critics, fake_critics)
            critic_optimizer.zero_grad()
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(critics.parameters(), 10.0)
            critic_optimizer.step()

            # Generator GAN step: evaluate real & fake under the SAME updated critic weights
            for p in critics.parameters():
                p.requires_grad_(False)
            try:
                with torch.no_grad():
                    real_critics_gen = critics(real_crops)
                fake_critics_gen = critics(fake_crops)
                adv_loss, match_loss = generator_gan_loss(real_critics_gen, fake_critics_gen)
                # Feature matching is averaged over ~35 layers (~0.05); scale 20x so FM anchors harmonics (~2:1 vs adv)
                gan_term = adv_loss + 20.0 * match_loss
                gan_ramp = min(1.0, (step - gan_ramp_origin + 1) / max(args.gan_warmup, 1))
                target_ratio = args.gan_ratio * gan_ramp
                grad_rec = torch.autograd.grad(aux["reconstruction"], aux["wave"], retain_graph=True)[0]
                grad_gan = torch.autograd.grad(gan_term, aux["wave"], retain_graph=True)[0]
                gan_scale = (target_ratio * grad_rec.norm() / grad_gan.norm().clamp_min(1e-6)).clamp(0.0, 10.0).detach()
                gen_loss = loss + gan_scale * gan_term
                optimizer.zero_grad()
                gen_loss.backward()
                torch.nn.utils.clip_grad_norm_(system.parameters(), 1.0)
                optimizer.step()
            finally:
                for p in critics.parameters():
                    p.requires_grad_(True)

            terms["d_loss"] = d_loss.detach()
            terms["adv_loss"] = adv_loss.detach()
            terms["match_loss"] = match_loss.detach()
            terms["gan_scale"] = gan_scale.detach()
        else:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(system.parameters(), 1.0)
            optimizer.step()

        for k, v in terms.items():
            if isinstance(v, torch.Tensor):
                rolling_terms[k] += v.item()
            elif isinstance(v, (int, float)):
                rolling_terms[k] += float(v)
        rolling_count += 1

        # Periodic logging
        if step % args.log_every == 0 or step == args.steps:
            elapsed = time.time() - start_time
            avg_terms = {k: v / rolling_count for k, v in rolling_terms.items()}
            msg = (
                f"Step {step:6d}/{args.steps} | LR {step_lr:.2e} | TP {tp:.2f} | "
                f"Loss {avg_terms.get('base_loss', 0.0):.4f} | Mel {avg_terms.get('mel', 0.0):.4f} | "
                f"STFT {avg_terms.get('stft', 0.0):.4f} | Dur {avg_terms.get('duration', 0.0):.4f} | "
                f"Pitch {avg_terms.get('pitch', 0.0):.4f} | Rate {(step - start_step + 1) / max(elapsed, 1e-6):.1f} steps/s"
            )
            if step >= args.gan_start:
                msg += f" | D-Loss {avg_terms.get('d_loss', 0.0):.4f}"
            print(msg)

            log_entry = {
                "step": step,
                "elapsed": elapsed,
                "lr": step_lr,
                "tp": tp,
                **avg_terms
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")

            rolling_terms.clear()
            rolling_count = 0

        # Periodic validation & listening samples
        if (val_dataset is not None or step % args.save_every == 0) and (step % args.eval_every == 0 or step == args.steps):
            if val_dataset is not None:
                val_metrics = evaluate_validation(system, val_dataset, device)
                val_msg = (
                    f"[Val @ Step {step:6d}] Loss {val_metrics.get('base_loss', 0.0):.4f} | "
                    f"Mel {val_metrics.get('mel', 0.0):.4f} | STFT {val_metrics.get('stft', 0.0):.4f} | "
                    f"PitchErr {val_metrics.get('pitch_error_semitones', 0.0):.2f}st | "
                    f"VoicingAcc {val_metrics.get('voicing_accuracy', 0.0)*100:.1f}%"
                )
                print(val_msg)
                val_entry = {"step": step, "elapsed": time.time() - start_time, **val_metrics}
                with val_log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(val_entry) + "\n")

                cur_val_loss = val_metrics.get("base_loss", float("inf"))
                if cur_val_loss < best_val_loss:
                    best_val_loss = cur_val_loss
                    best_path = args.output / "checkpoint_best.pt"
                    export_model(system.model, best_path, step=step, annotation=train_dataset.annotation, trained_speakers=trained_speakers, voice_samples=voice_samples)
                    print(f"[Best Checkpoint] New best val loss {best_val_loss:.4f} -> {best_path}")

            generate_listening_samples(system.model, args.output, step)
        # Periodic checkpoint
        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = args.output / f"checkpoint_{step:06d}.pt"
            export_model(system.model, ckpt_path, step=step, annotation=train_dataset.annotation, trained_speakers=trained_speakers, voice_samples=voice_samples)
            latest_path = args.output / "checkpoint_latest.pt"
            export_model(system.model, latest_path, step=step, annotation=train_dataset.annotation, trained_speakers=trained_speakers, voice_samples=voice_samples)
            atomic_save({
                "step": step,
                "critics": _to_cpu(critics.state_dict()),
                "optimizer": _to_cpu(optimizer.state_dict()),
                "critic_optimizer": _to_cpu(critic_optimizer.state_dict()),
                "sampler": sampler.state(),
                "best_val_loss": best_val_loss,
            }, args.output / "training_state.pt")
            print(f"[Checkpoint] Exported step {step} -> {ckpt_path}")

    print(f"Training finished successfully in {time.time() - start_time:.1f}s.")


if __name__ == "__main__":
    main()
