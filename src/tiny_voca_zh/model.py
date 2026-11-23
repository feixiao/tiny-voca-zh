"""tiny-voca-zh: Feed-forward transformer with a pitch-driven source-filter head.

All weights start random or load from trained checkpoints.
Tensor conventions: hidden [B, T, C], frame features [B, T], waveform [B, S].
Acoustic frame i is centred on sample `i * hop`.

    phoneme + stress + voice -> transformer encoder -> duration predictor
        -> repeat tokens by duration (supervised durations while training)
        -> frame transformer A -> pitch / voicing / energy
        -> frame transformer B -> filter parameters
        -> harmonic pulse train (from pitch) and noise, each shaped by its
           time-varying filter in the STFT domain -> 24 kHz waveform
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from .config import Config
from .text import CONSONANTS, PHONE_IDS, PUNCTUATION, SYMBOL_TO_ID, VOWELS


class UtteranceTooLong(ValueError):
    """The utterance needs more frames than `max_frames`: split the input."""


def length_mask(lengths, size=None):
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def rotary_table(size, width, device):
    inverse = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x, table):
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    """Self-attention with rotary (relative) position embeddings."""

    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x, mask, table):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            rotate(q, table),
            rotate(k, table),
            v,
            attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0
        )
        return self.out(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.channels)
        self.attention = Attention(c.channels, c.heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels)
        self.expand = nn.Linear(c.channels, c.feedforward)
        self.project = nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, mask, table):
        keep = mask[..., None]
        x = (x + self.dropout(self.attention(self.norm1(x), mask, table))) * keep
        y = self.depthwise((self.norm2(x) * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(y))))
        return (x + self.dropout(y)) * keep


class Stack(nn.Module):
    def __init__(self, c: Config, layers: int):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.norm = nn.LayerNorm(c.channels)
        self.width = c.channels // c.heads

    def forward(self, x, mask):
        table = rotary_table(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x, mask, table)
        return self.norm(x) * mask[..., None]


class Predictor(nn.Module):
    def __init__(self, c: Config, outputs: int):
        super().__init__()
        p = c.predictor_channels
        self.conv1 = nn.Conv1d(c.channels, p, 3, padding=1)
        self.conv2 = nn.Conv1d(p, p, 3, padding=1)
        self.norm1, self.norm2 = nn.LayerNorm(p), nn.LayerNorm(p)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(p, outputs)

    def forward(self, x, mask):
        x = self.conv1((x * mask[..., None]).transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm1(F.gelu(x))) * mask[..., None]
        x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm2(F.gelu(x)))
        return self.out(x) * mask[..., None]


def pulse_train(f0, sample_rate, hop, limit=0.22, phase=None, max_harmonics=64, schroeder=True):
    """Band-limited pulse train [B, T*hop] with unit power for f0 [B, T] in Hz."""
    frames = f0.shape[1]
    calc_dtype = torch.float32 if f0.device.type == "mps" else torch.float64
    knots = torch.log(f0.to(calc_dtype).clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(frames * hop, device=f0.device, dtype=calc_dtype) / hop
    low = position.floor().long()
    weight = position - low
    frequency = torch.exp(knots[:, low] * (1 - weight) + knots[:, low + 1] * weight)
    theta = 2 * math.pi * torch.cumsum(frequency / sample_rate, dim=1)
    if phase is not None:
        theta = theta + phase.to(calc_dtype)[:, None]
    if not schroeder:
        theta = torch.remainder(theta, 2 * math.pi)
        harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
        whole = torch.floor(harmonics)
        denominator = 2 * torch.sin(theta / 2)
        tiny = denominator.abs() < 1e-7
        core = torch.where(
            tiny,
            whole,
            torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5
        )
        wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
        return (wave * torch.sqrt(2.0 / harmonics)).float()

    cutoff = limit * sample_rate
    if f0.device.type == "cpu":
        active_k = min(max_harmonics, max(1, int(cutoff / float(frequency.min().clamp_min(1.0)))))
    else:
        active_k = max_harmonics
    theta32 = torch.remainder(theta, 2 * math.pi).float()
    freq32 = frequency.float()
    k = torch.arange(1, active_k + 1, device=f0.device, dtype=torch.float32)
    h_freq = freq32.unsqueeze(-1) * k
    amp = ((cutoff - h_freq) / (0.25 * cutoff)).clamp(0.0, 1.0)
    phi = math.pi * k * (k - 1) / 32.0
    wave = (amp * torch.cos(theta32.unsqueeze(-1) * k + phi)).sum(-1)
    power = (0.5 * (amp ** 2).sum(-1)).clamp_min(1e-6)
    return wave / torch.sqrt(power)


def smooth_voiced_gate(voiced, hop):
    """Linearly interpolate frame-level voiced confidence [B, T] to sample-level gate [B, T*hop]."""
    if voiced.ndim == 2:
        voiced = voiced[:, None, :]
    gate = F.interpolate(voiced.float(), size=voiced.shape[-1] * hop, mode="linear", align_corners=False)
    return gate[:, 0].clamp(0.0, 1.0)


def filtered(source, response, fft, hop, window):
    """Time-varying filtering: response [B, frames, bins] multiplies the STFT."""
    spectrum = torch.stft(source, fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
    if spectrum.shape[-1] != response.shape[1]:
        raise ValueError("filter frames do not match the source")
    return torch.istft(spectrum * response.transpose(1, 2), fft, hop, window=window, center=True, length=source.shape[-1])


def cepstrum_response(causal, anticausal, fft):
    """Complex frequency response exp(FFT(cepstrum))."""
    buffer = causal.new_zeros(*causal.shape[:-1], fft)
    buffer[..., :causal.shape[-1]] = causal
    if anticausal is not None:
        buffer[..., fft - anticausal.shape[-1]:] = anticausal.flip(-1)
    spectrum = torch.fft.rfft(buffer, dim=-1)
    return torch.polar(torch.exp(spectrum.real.clamp(-14, 6)), spectrum.imag)


class SourceFilter(nn.Module):
    """Harmonic-plus-noise synthesis controlled per frame by two linear heads."""

    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.harmonic_steps = c.hop // c.synth_hop
        self.noise_steps = c.hop // c.noise_hop
        self.harmonic = nn.Linear(c.channels, c.cep_causal + c.cep_anti + self.harmonic_steps)
        self.noise = nn.Linear(c.channels, c.noise_cep + self.noise_steps)
        for head, level in ((self.harmonic, -1.5), (self.noise, -2.5)):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            head.bias.data[0] = level

        def lifter(size, first):
            scale = 1.0 / (1.0 + torch.arange(first, first + size, dtype=torch.float32) / 4)
            if first == 0:
                scale[0] = 2.0
            return scale

        self.register_buffer("causal_lifter", lifter(c.cep_causal, 0), persistent=False)
        self.register_buffer("anti_lifter", lifter(c.cep_anti, 1), persistent=False)
        self.register_buffer("noise_lifter", lifter(c.noise_cep, 0), persistent=False)
        self.register_buffer("synth_window", torch.hann_window(c.synth_fft), persistent=False)
        self.register_buffer("noise_window", torch.hann_window(c.noise_fft), persistent=False)

    @staticmethod
    def _take(values, index):
        if values.shape[0] == 1:
            return values[:, index[0]]
        return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

    def _subframes(self, frames, lengths, steps):
        if len(lengths) == 1:
            max_val = max(0, steps * int(lengths[0]) - 1)
            return torch.arange(steps * frames + 3, device=lengths.device)[None].clamp_max(max_val)
        sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(len(lengths), -1)
        return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])
    @staticmethod
    def _shape(source, response, fft, hop, window):
        return filtered(F.pad(source, (0, fft // 2)), response, fft, hop, window)[:, :source.shape[-1]]

    def forward(self, hidden, f0, lengths, noise=None, phase=None, voiced=None, timbre_tilt=0.0):
        c = self.config
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            single_full = len(lengths) == 1 and int(lengths[0]) == frames
            audible = None if single_full else length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]

            # Harmonic branch
            h = self.harmonic(hidden)
            split = c.cep_causal + c.cep_anti
            sub = self._subframes(frames, lengths, self.harmonic_steps)
            here = sub // self.harmonic_steps
            following = ((sub + 1) // self.harmonic_steps).clamp_max(frames - 1) if single_full else torch.minimum((sub + 1) // self.harmonic_steps, last)
            hl = torch.cat((h[..., :c.cep_causal] * self.causal_lifter, h[..., c.cep_causal:split] * self.anti_lifter), dim=-1)
            cep = 0.5 * (self._take(hl, here) + self._take(hl, following))
            h_gain = h[..., split:].flatten(1).gather(1, sub)[..., None]
            if timbre_tilt != 0.0:
                causal = torch.cat((cep[..., :1] + h_gain, cep[..., 1:2] + timbre_tilt, cep[..., 2:c.cep_causal]), dim=-1)
            else:
                causal = torch.cat((cep[..., :1] + h_gain, cep[..., 1:c.cep_causal]), dim=-1)
            harmonic_response = cepstrum_response(causal, cep[..., c.cep_causal:], c.synth_fft)

            # Noise branch
            n = self.noise(hidden)
            sub = self._subframes(frames, lengths, self.noise_steps)
            shape = self._take(n[..., :c.noise_cep] * self.noise_lifter, sub // self.noise_steps)
            n_gain = n[..., c.noise_cep:].flatten(1).gather(1, sub)[..., None]
            if timbre_tilt != 0.0:
                shape = torch.cat((shape[..., :1] + n_gain, shape[..., 1:2] + 0.5 * timbre_tilt, shape[..., 2:]), dim=-1)
            else:
                shape = torch.cat((shape[..., :1] + n_gain, shape[..., 1:]), dim=-1)
            noise_response = cepstrum_response(shape, None, c.noise_fft)

            if len(lengths) == 1 and f0.shape[1] == frames:
                f0 = f0.float()
            else:
                f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(
                f0,
                c.sample_rate,
                c.hop,
                limit=c.harmonic_limit,
                phase=phase,
                max_harmonics=getattr(c, "max_harmonics", 64),
                schroeder=getattr(c, "schroeder_phase", True),
            )
            if audible is not None:
                pulses = pulses * audible
            if voiced is not None:
                if len(lengths) == 1 and voiced.shape[1] == frames:
                    voiced_aligned = voiced.float()
                else:
                    voiced_aligned = voiced.float().gather(1, torch.minimum(torch.arange(frames, device=voiced.device)[None], last))
                pulses = pulses * smooth_voiced_gate(voiced_aligned, c.hop)
            if noise is None:
                noise = torch.randn(hidden.shape[0], samples, device=hidden.device)
            if audible is not None:
                noise = noise * audible
            wave = (self._shape(pulses, harmonic_response, c.synth_fft, c.synth_hop, self.synth_window)
                    + self._shape(noise, noise_response, c.noise_fft, c.noise_hop, self.noise_window))
            return wave if audible is None else wave * audible


class TinyVocaZh(nn.Module):
    """End-to-end Mandarin Chinese Text-to-Speech Model."""

    def __init__(self, config=Config()):
        super().__init__()
        self.config = c = config
        self.tokens = nn.Embedding(c.vocab_size, c.channels, padding_idx=0)
        self.stress = nn.Embedding(c.num_stress, c.channels)
        self.voices = nn.Embedding(len(c.speakers), c.channels)
        self.encoder = Stack(c, c.encoder_layers)

        # Duration predictor: log(1 + frames) and pause logit
        self.duration = Predictor(c, 2)
        self.frame_voices = nn.Embedding(len(c.speakers), c.channels)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)

        # Prosody: log(F0/reference), voiced logit, normalized log RMS energy
        self.prosody_head = nn.Linear(c.channels, 3)
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        self.vocoder = SourceFilter(c)

        phones = torch.zeros(c.vocab_size, dtype=torch.bool)
        phones[[pid for pid in sorted(PHONE_IDS) if pid < c.vocab_size]] = True
        self.register_buffer("phone_tokens", phones, persistent=False)

        vowels = torch.zeros(c.vocab_size, dtype=torch.bool)
        vowels[[SYMBOL_TO_ID[v] for v in VOWELS if SYMBOL_TO_ID[v] < c.vocab_size]] = True
        self.register_buffer("vowel_tokens", vowels, persistent=False)

        voiced_phones = set(VOWELS) | {"m", "n", "l", "r", "y", "w"}
        voiced = torch.zeros(c.vocab_size, dtype=torch.bool)
        voiced[[SYMBOL_TO_ID[p] for p in voiced_phones if p in SYMBOL_TO_ID and SYMBOL_TO_ID[p] < c.vocab_size]] = True
        self.register_buffer("voiced_tokens", voiced, persistent=False)

        unvoiced_consonants = set(CONSONANTS) - {"m", "n", "l", "r", "y", "w"}
        unvoiced = torch.zeros(c.vocab_size, dtype=torch.bool)
        unvoiced[[SYMBOL_TO_ID[p] for p in unvoiced_consonants if p in SYMBOL_TO_ID and SYMBOL_TO_ID[p] < c.vocab_size]] = True
        self.register_buffer("unvoiced_tokens", unvoiced, persistent=False)

        punct = torch.zeros(c.vocab_size, dtype=torch.bool)
        punct[[SYMBOL_TO_ID[p] for p in PUNCTUATION if p in SYMBOL_TO_ID and SYMBOL_TO_ID[p] < c.vocab_size]] = True
        self.register_buffer("punct_tokens", punct, persistent=False)

    def encode(self, tokens, stress, lengths, speakers):
        if tokens.ndim != 2 or stress.shape != tokens.shape or lengths.shape != (tokens.shape[0],) or speakers.shape != lengths.shape:
            raise ValueError("expected tokens[B,N], stress[B,N], lengths[B], speakers[B]")
        if tokens.shape[1] > self.config.max_tokens or bool((lengths < 1).any()) or bool((lengths > tokens.shape[1]).any()):
            raise ValueError("invalid token length")
        mask = length_mask(lengths, tokens.shape[1])
        x = (self.tokens(tokens) + self.stress(stress) + self.voices(speakers)[:, None]) * mask[..., None]
        return self.encoder(x, mask), mask

    def _expand_frames(self, hidden, durations, token_mask, speakers):
        if durations.shape != token_mask.shape or bool((durations < 0).any()) or bool((durations[~token_mask] != 0).any()):
            raise ValueError("invalid durations")
        lengths = durations.sum(1)
        if bool((lengths < 1).any()):
            raise ValueError("utterance has no frames")
        if bool((lengths > self.config.max_frames).any()):
            raise UtteranceTooLong("utterance exceeds max_frames; split the input")
        size = int(lengths.max())
        ends = durations.cumsum(1)
        frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
        index = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
        dur_owned = durations.gather(1, index)
        owned = dur_owned.clamp_min(1)
        offset = frame - (ends.gather(1, index) - dur_owned)
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        mask = frame < lengths[:, None]
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + self.frame_position(features) + self.frame_voices(speakers)[:, None]
        return expanded * mask[..., None], mask, lengths, index

    def expand(self, hidden, durations, token_mask, speakers):
        """Repeat token states by integer durations and add frame position features."""
        frames, mask, lengths, _ = self._expand_frames(hidden, durations, token_mask, speakers)
        return frames, mask, lengths

    def predict_prosody(self, frames, frame_mask):
        hidden = self.prosody_stack(frames, frame_mask)
        return hidden, self.prosody_head(hidden) * frame_mask[..., None]

    @staticmethod
    def hard_prosody(prediction):
        return torch.stack((
            prediction[..., 0].clamp(-2.0, 1.5),
            (prediction[..., 1] > 0).to(prediction.dtype),
            prediction[..., 2].clamp(-4.5, 3.0)
        ), dim=-1)

    def decode(self, prosody_hidden, condition, frame_mask):
        return self.acoustic_stack((prosody_hidden + self.prosody_projection(condition)) * frame_mask[..., None], frame_mask)

    def frequency(self, log_f0):
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)

    def predict_durations(self, hidden, mask, tokens, speed=1.0, max_punct_frames=80):
        output = self.duration(hidden, mask).float()
        frames = torch.round(torch.expm1(output[..., 0].clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        if max_punct_frames is not None and max_punct_frames > 0:
            is_punct = self.punct_tokens[tokens]
            frames = torch.where(is_punct, frames.clamp_max(max_punct_frames), frames)
        present = self.phone_tokens[tokens] | (output[..., 1] > 0)
        return torch.where(present, frames, torch.zeros_like(frames)) * mask

    @staticmethod
    def widen_pitch(prosody, frame_mask, pitch_range):
        if pitch_range == 1.0:
            return prosody
        voiced = ((prosody[..., 1] > 0) & frame_mask).to(prosody.dtype)
        mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = mean + (prosody[..., 0] - mean) * pitch_range
        return torch.cat((pitch[..., None], prosody[..., 1:]), dim=-1) * frame_mask[..., None]

    @staticmethod
    def pitch_wobble(shape, semitones, seed, device):
        generator = torch.Generator().manual_seed(seed + 7919)
        fast = torch.randn(shape, generator=generator)
        slow = F.avg_pool1d(torch.randn(shape[0], 1, shape[1] + 16, generator=generator), 17, stride=1)[:, 0]
        slow = slow / slow.std().clamp_min(1e-6)
        return ((2 * slow + fast) / (5 ** 0.5) * semitones * math.log(2) / 12).to(device)

    def pause_gate(self, phone, dtype):
        hop = self.config.hop
        active = F.max_pool1d(F.pad(phone.to(dtype)[:, None], (1, 0)), kernel_size=2, stride=1)
        gate = active[..., None].expand(-1, -1, -1, hop).reshape(phone.shape[0], 1, phone.shape[1] * hop)
        return F.avg_pool1d(F.pad(gate, (hop // 2, hop // 2), mode="replicate"), kernel_size=hop + 1, stride=1)[:, 0]

    @torch.inference_mode()
    def synthesize(
        self,
        tokens,
        stress,
        lengths,
        speakers,
        speed=1.0,
        pitch_shift=0.0,
        seed=0,
        pitch_range=1.0,
        pitch_jitter=0.0,
        voiced_vowels=True,
        max_punct_frames=80,
        timbre_tilt=0.0
    ):
        """Free-running Mandarin TTS synthesis."""
        if not math.isfinite(speed) or not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
            raise ValueError("speed must be between 0.25 and 4, pitch_shift finite and pitch_range between 0 and 3")
        hidden, mask = self.encode(tokens, stress, lengths, speakers)
        durations = self.predict_durations(hidden, mask, tokens, speed, max_punct_frames=max_punct_frames)
        frames, frame_mask, frame_lengths, owner = self._expand_frames(hidden, durations, mask, speakers)
        prosody_hidden, prosody = self.predict_prosody(frames, frame_mask)
        phone = self.phone_tokens[tokens].gather(1, owner) & frame_mask
        if voiced_vowels:
            is_voiced = self.voiced_tokens[tokens].gather(1, owner) & frame_mask
            is_unvoiced = self.unvoiced_tokens[tokens].gather(1, owner) & frame_mask
            v_logit = prosody[..., 1]
            v_logit = torch.where(is_voiced, v_logit.clamp_min(2.0), v_logit)
            v_logit = torch.where(is_unvoiced, v_logit.clamp_max(-2.0), v_logit)
            prosody = torch.cat((
                prosody[..., :1],
                v_logit[..., None],
                prosody[..., 2:]
            ), dim=-1)
        prosody = self.widen_pitch(prosody, frame_mask, pitch_range)
        acoustic = self.decode(prosody_hidden, self.hard_prosody(prosody), frame_mask)

        if len(frame_lengths) == 1:
            noise = torch.randn(
                (1, int(frame_lengths[0]) * self.config.hop),
                generator=torch.Generator().manual_seed(seed),
            )
        else:
            noise = nn.utils.rnn.pad_sequence([
                torch.randn(int(n) * self.config.hop, generator=torch.Generator().manual_seed(seed + row))
                for row, n in enumerate(frame_lengths)
            ], batch_first=True)

        pitch = prosody[..., 0] + pitch_shift
        if pitch_jitter > 0:
            pitch = pitch + self.pitch_wobble(pitch.shape, pitch_jitter, seed, pitch.device)

        gate = self.pause_gate(phone, hidden.dtype)
        voiced = (prosody[..., 1] > 0).float()
        wave = self.vocoder(acoustic, self.frequency(pitch), frame_lengths, noise=noise.to(hidden.device) * gate, voiced=voiced, timbre_tilt=timbre_tilt) * gate
        return wave, frame_lengths * self.config.hop, {
            "durations": durations,
            "prosody": prosody,
            "pitch": pitch,
            "frame_mask": frame_mask
        }
