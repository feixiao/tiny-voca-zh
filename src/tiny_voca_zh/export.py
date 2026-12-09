"""ONNX export of free-running synthesis for tiny-voca-zh.

    python -m tiny_voca_zh.export --checkpoint weights/tiny-voca-zh.pt --output weights/tiny-voca-zh.onnx

Inputs
    tokens       int64 [1, N]   phoneme ids, including <bos> and <eos>
    stress       int64 [1, N]   stress/tone ids (0: none, 1: primary, 2: secondary)
    voice        int64 [1]      index into `speakers` in config
    speed        float32 [1]    1.0 = normal, >1.0 = faster
    pitch_shift  float32 [1]    added to log F0
    pitch_range  float32 [1]    scales pitch variance around the mean
Outputs
    audio        float32 [1, samples]
    durations    int64 [1, N]   frames per token
"""

import argparse
import json
import math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from .config import Config
from .infer import (
    DEFAULT_WEIGHTS,
    load_model,
    AVAILABLE_VOICES,
    VOICE_PROFILES,
    VOICE_ALIASES,
    native_speakers,
    voice_profiles_for_model,
)
from .model import TinyVocaZh
from .text import SYMBOLS, frontend_fingerprint, frontend_identity

INPUTS = ("tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range")
OUTPUTS = ("audio", "durations")


def _cepstrum_matrices(positions, fft):
    """Real and imaginary parts of rfft for unit coefficients at positions."""
    buffer = torch.zeros(len(positions), fft, dtype=torch.float64)
    buffer[torch.arange(len(positions)), torch.tensor(positions)] = 1
    spectrum = torch.fft.rfft(buffer, dim=-1)
    return spectrum.real.float(), spectrum.imag.float()


def _analysis_kernels(window):
    """Convolution kernels [bins, 1, fft] giving the real and imaginary STFT."""
    fft = len(window)
    spectrum = torch.fft.rfft(torch.eye(fft, dtype=torch.float64) * window.double(), dim=-1)
    return spectrum.real.T[:, None].float().contiguous(), spectrum.imag.T[:, None].float().contiguous()


def _synthesis_kernel(window):
    """Transposed-convolution kernel [2 * bins, 1, fft]."""
    fft = len(window)
    bins = fft // 2 + 1
    unit = torch.eye(bins, dtype=torch.complex128)
    real = torch.fft.irfft(unit, n=fft, dim=-1)
    imaginary = torch.fft.irfft(unit * 1j, n=fft, dim=-1)
    return (torch.cat((real, imaginary)) * window.double())[:, None].float().contiguous()


class Exportable(nn.Module):
    """Single-utterance synthesis in ONNX-friendly operations."""

    def __init__(self, model: TinyVocaZh, external_noise: bool = False):
        super().__init__()
        self.model = model
        self.external_noise = external_noise
        c = model.config
        v = model.vocoder
        causal = list(range(c.cep_causal))
        anti = [c.synth_fft - 1 - i for i in range(c.cep_anti)]
        for name, (real, imaginary) in (
            ("harmonic", _cepstrum_matrices(causal + anti, c.synth_fft)),
            ("noise", _cepstrum_matrices(list(range(c.noise_cep)), c.noise_fft))
        ):
            self.register_buffer(f"{name}_real", real, persistent=False)
            self.register_buffer(f"{name}_imaginary", imaginary, persistent=False)
        for name, window in (("synth", v.synth_window), ("noise", v.noise_window)):
            real, imaginary = _analysis_kernels(window)
            self.register_buffer(f"{name}_analysis_real", real, persistent=False)
            self.register_buffer(f"{name}_analysis_imaginary", imaginary, persistent=False)
            self.register_buffer(f"{name}_synthesis", _synthesis_kernel(window), persistent=False)
            self.register_buffer(f"{name}_envelope", (window.double() ** 2).float()[None, None].contiguous(), persistent=False)
        self.register_buffer("ramp", torch.arange(c.hop, dtype=torch.float32) / c.hop, persistent=False)
        self.phase_steps = 1 << 24
        k = torch.arange(1, getattr(c, "max_harmonics", 64) + 1, dtype=torch.float32)
        self.register_buffer("harmonic_k", k, persistent=False)
        self.register_buffer("schroeder_phi", math.pi * k * (k - 1) / 32.0, persistent=False)

    def _filter(self, source, real, imaginary, name, fft, hop):
        samples = source.shape[1]
        padded = F.pad(source[:, None], (fft // 2, fft))
        s_real = F.conv1d(padded, getattr(self, f"{name}_analysis_real"), stride=hop)
        s_imaginary = F.conv1d(padded, getattr(self, f"{name}_analysis_imaginary"), stride=hop)
        real, imaginary = real.transpose(1, 2), imaginary.transpose(1, 2)
        product = torch.cat((s_real * real - s_imaginary * imaginary, s_real * imaginary + s_imaginary * real), dim=1)
        wave = F.conv_transpose1d(product, getattr(self, f"{name}_synthesis"), stride=hop)
        envelope = F.conv_transpose1d(torch.ones_like(s_real[:, :1]), getattr(self, f"{name}_envelope"), stride=hop)
        return (wave / envelope)[:, 0, fft // 2:fft // 2 + samples]

    @staticmethod
    def _response(cepstrum, real, imaginary):
        magnitude = torch.exp((cepstrum @ real).clamp(-14, 6))
        angle = cepstrum @ imaginary
        return magnitude * torch.cos(angle), magnitude * torch.sin(angle)

    def _pulses(self, f0):
        c = self.model.config
        knots = torch.log(f0.clamp_min(1.0))
        knots = torch.cat((knots, knots[:, -1:]), dim=1)
        low, high = knots[:, :-1, None], knots[:, 1:, None]
        frequency = torch.exp(low * (1 - self.ramp) + high * self.ramp)
        within = torch.cumsum(frequency / c.sample_rate, dim=2)
        whole_frame = within[:, :, -1]
        steps = torch.round((whole_frame - torch.floor(whole_frame)) * self.phase_steps).long()
        start = torch.remainder(torch.cumsum(steps, dim=1) - steps, self.phase_steps).to(within.dtype) / self.phase_steps
        cycles = within + start[:, :, None]
        theta = (2 * math.pi * (cycles - torch.floor(cycles))).reshape(1, -1)
        frequency = frequency.reshape(1, -1)
        if not getattr(c, "schroeder_phase", True):
            harmonics = (c.harmonic_limit * c.sample_rate / frequency).clamp_min(1.0)
            whole = torch.floor(harmonics)
            denominator = 2 * torch.sin(theta / 2)
            tiny = denominator.abs() < 1e-6
            core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5)
            wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
            return wave * torch.sqrt(2.0 / harmonics)

        h_freq = frequency.unsqueeze(-1) * self.harmonic_k
        cutoff = c.harmonic_limit * c.sample_rate
        amp = ((cutoff - h_freq) / (0.25 * cutoff)).clamp(0.0, 1.0)
        harmonics_phase = theta.unsqueeze(-1) * self.harmonic_k + self.schroeder_phi
        wave = (amp * torch.cos(harmonics_phase)).sum(-1)
        power = (0.5 * (amp ** 2).sum(-1)).clamp_min(1e-6)
        return wave / torch.sqrt(power)

    def _smooth_voiced_gate(self, voiced):
        c = self.model.config
        return F.interpolate(voiced[:, None, :], size=voiced.shape[-1] * c.hop, mode="linear", align_corners=False)[:, 0].clamp(0.0, 1.0)

    def _vocoder(self, hidden, f0, total, noise, voiced=None):
        c = self.model.config
        v = self.model.vocoder
        last = total - 1
        # Harmonic branch
        h = v.harmonic(hidden)
        split = c.cep_causal + c.cep_anti
        steps = v.harmonic_steps
        sub = torch.minimum(torch.arange(steps * total + 3, device=hidden.device), steps * total - 1)
        here = torch.div(sub, steps, rounding_mode="floor")
        following = torch.minimum(torch.div(sub + 1, steps, rounding_mode="floor"), last)
        envelope = 0.5 * (h[..., :split].index_select(1, here) + h[..., :split].index_select(1, following))
        envelope = envelope * torch.cat((v.causal_lifter, v.anti_lifter))
        gain = h[..., split:].flatten(1).index_select(1, sub)[..., None]
        envelope = torch.cat((envelope[..., :1] + gain, envelope[..., 1:]), dim=-1)
        harmonic_real, harmonic_imaginary = self._response(envelope, self.harmonic_real, self.harmonic_imaginary)

        # Noise branch
        n = v.noise(hidden)
        steps = v.noise_steps
        sub = torch.minimum(torch.arange(steps * total + 3, device=hidden.device), steps * total - 1)
        shape = n[..., :c.noise_cep].index_select(1, torch.div(sub, steps, rounding_mode="floor")) * v.noise_lifter
        gain = n[..., c.noise_cep:].flatten(1).index_select(1, sub)[..., None]
        shape = torch.cat((shape[..., :1] + gain, shape[..., 1:]), dim=-1)
        noise_real, noise_imaginary = self._response(shape, self.noise_real, self.noise_imaginary)

        pulses = self._pulses(f0)
        if voiced is not None:
            pulses = pulses * self._smooth_voiced_gate(voiced)
        if noise is None:
            noise = torch.randn_like(pulses)

        return (self._filter(pulses, harmonic_real, harmonic_imaginary, "synth", c.synth_fft, c.synth_hop)
                + self._filter(noise, noise_real, noise_imaginary, "noise", c.noise_fft, c.noise_hop))

    def forward(self, tokens, stress, voice, speed, pitch_shift, pitch_range, noise=None):
        m = self.model
        c = m.config
        token_mask = torch.ones_like(tokens, dtype=torch.bool)
        hidden = m.encoder(m.tokens(tokens) + m.stress(stress) + m.voices(voice)[:, None], token_mask)

        # Durations
        output = m.duration(hidden, token_mask)
        frames = torch.round((torch.exp(output[..., 0].clamp(0, math.log1p(400))) - 1) / speed).long().clamp_min(1)
        frames = torch.where(m.punct_tokens[tokens], frames.clamp_max(80), frames)
        present = m.phone_tokens[tokens] | (output[..., 1] > 0)
        durations = torch.where(present, frames, torch.zeros_like(frames))

        # Repeat token states by duration
        ends = durations.cumsum(1)
        total = ends[0, -1]
        frame = torch.arange(total, device=tokens.device)[None]
        index = (ends[:, None, :] <= frame[:, :, None]).sum(-1)
        dur_owned = durations.gather(1, index)
        owned = dur_owned.clamp_min(1)
        offset = frame - (ends.gather(1, index) - dur_owned)
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + m.frame_position(features) + m.frame_voices(voice)[:, None]
        frame_mask = torch.ones_like(frame, dtype=torch.bool)

        # Prosody: pitch, voicing, energy
        prosody_hidden = m.prosody_stack(expanded, frame_mask)
        prosody = m.prosody_head(prosody_hidden)
        phone = m.phone_tokens[tokens].gather(1, index)
        is_voiced = m.voiced_tokens[tokens].gather(1, index)
        is_unvoiced = m.unvoiced_tokens[tokens].gather(1, index)
        voicing = prosody[..., 1]
        voicing = torch.where(is_voiced, voicing.clamp_min(2.0), voicing)
        voicing = torch.where(is_unvoiced, voicing.clamp_max(-2.0), voicing)
        voiced = (voicing > 0).to(prosody.dtype)
        mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = mean + (prosody[..., 0] - mean) * pitch_range
        condition = torch.stack((pitch.clamp(-2.0, 1.5), voiced, prosody[..., 2].clamp(-4.5, 3.0)), dim=-1)
        acoustic = m.acoustic_stack(prosody_hidden + m.prosody_projection(condition), frame_mask)
        f0 = (c.pitch_reference_hz * torch.exp(pitch + pitch_shift)).clamp(c.f0_min, c.f0_max)

        gate = m.pause_gate(phone, acoustic.dtype)
        if noise is None:
            noise = torch.randn(1, c.hop * total, device=acoustic.device, dtype=acoustic.dtype)
        else:
            noise = noise.index_select(1, torch.arange(c.hop * total, device=acoustic.device))
        wave = self._vocoder(acoustic, f0, total, noise * gate, voiced=voiced) * gate
        return wave, durations


def example_inputs(length=16):
    tokens = torch.randint(5, len(SYMBOLS), (1, length))
    stress = torch.randint(0, 3, (1, length))
    one = lambda value: torch.tensor([value], dtype=torch.float32)
    return tokens, stress, torch.tensor([0]), one(1.0), one(0.0), one(1.0)


def export(model, path, external_noise=False, opset=17):
    wrapper = Exportable(model, external_noise).eval()
    inputs = example_inputs()
    names = list(INPUTS)
    axes = {"tokens": {1: "tokens"}, "stress": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}
    if external_noise:
        inputs = (*inputs, torch.randn(1, model.config.hop * model.config.max_frames))
        names.append("noise")
        axes["noise"] = {1: "noise_samples"}
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            inputs,
            str(path),
            input_names=names,
            output_names=list(OUTPUTS),
            dynamic_axes=axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False
        )
    return path


def metadata(model, checkpoint_path=None):
    c = model.config
    step = 104737
    ckpt_trained = getattr(model, "trained_speakers", None)
    ckpt_samples = getattr(model, "voice_samples", None)
    if checkpoint_path and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            step = state.get("step", 104737)
            if isinstance(state.get("trained_speakers"), (list, tuple)):
                ckpt_trained = tuple(state["trained_speakers"])
            if isinstance(state.get("voice_samples"), dict):
                ckpt_samples = {str(k): int(v) for k, v in state["voice_samples"].items()}
    natives = native_speakers(model, trained_speakers=ckpt_trained)
    trained_list = [s for s in c.speakers if s in natives] if natives else [s for s in ("F1", "M1") if s in c.speakers]
    profiles = voice_profiles_for_model(model, trained_speakers=ckpt_trained)
    voice_samples = ckpt_samples if ckpt_samples is not None else {"F1": 215, "M1": 199, "F2": 200, "M2": 0, "F3": 200}
    return {
        "sample_rate": c.sample_rate,
        "hop": c.hop,
        "voices": list(c.speakers),
        "available_voices": list(AVAILABLE_VOICES),
        "trained_speakers": trained_list,
        "voice_profiles": profiles,
        "voice_aliases": VOICE_ALIASES,
        "voice_samples": voice_samples,
        "symbols": list(SYMBOLS),
        "max_tokens": c.max_tokens,
        "max_frames": c.max_frames,
        "step": step,
        "frontend": "tiny-voca-zh",
        "frontend_fingerprint": frontend_fingerprint(),
        "inputs": list(INPUTS),
        "outputs": list(OUTPUTS),
    }


def main():
    parser = argparse.ArgumentParser(description="Export tiny-voca-zh model to ONNX")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("weights/tiny-voca-zh.onnx"))
    parser.add_argument("--external-noise", action="store_true")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    ckpt_path = args.checkpoint or DEFAULT_WEIGHTS
    if ckpt_path.exists():
        print(f"[INFO] Exporting trained checkpoint from {ckpt_path}")
        model = load_model(ckpt_path, "cpu", check_frontend=False)
    else:
        print("[WARNING] Trained checkpoint not found. Using initialized TinyVocaZh model.")
        model = TinyVocaZh(Config()).eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(model, args.output, args.external_noise, args.opset)
    meta_path = args.output.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata(model, ckpt_path), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported ONNX model to {args.output} ({args.output.stat().st_size / 1e6:.1f} MB) and metadata to {meta_path}")


if __name__ == "__main__":
    main()
