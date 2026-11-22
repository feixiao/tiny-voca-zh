from dataclasses import asdict, dataclass
import hashlib
import json

CHECKPOINT_FORMAT = 4
ANNOTATION_VERSION = 3


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Config:
    # Acoustic features
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 600.0
    speakers: tuple[str, ...] = ("F1", "M1", "F2", "M2")

    # Mandarin Chinese phoneme tokens and 6 tones
    vocab_size: int = 80
    num_stress: int = 6

    # Text encoder and frame-level transformers
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    dropout: float = 0.1
    predictor_channels: int = 128

    # Source-filter waveform head
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.22
    max_harmonics: int = 64
    schroeder_phase: bool = True
    max_tokens: int = 512
    max_frames: int = 3000
    mel_mean: float = -5.0
    mel_scale: float = 5.0
    energy_mean: float = -4.0
    energy_scale: float = 2.0
    pitch_reference_hz: float = 200.0

    @property
    def acoustic_fingerprint(self):
        return _digest({
            "sample_rate": self.sample_rate,
            "hop": self.hop,
            "n_fft": self.n_fft,
            "n_mels": self.n_mels,
            "f0_min": self.f0_min,
            "f0_max": self.f0_max,
        })

    def to_dict(self):
        data = asdict(self)
        data["speakers"] = list(self.speakers)
        return data

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if "speakers" in data:
            data["speakers"] = tuple(data["speakers"])
        # Remove any legacy keys
        valid_keys = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)
