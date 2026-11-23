"""Training data: acoustic feature files joined with annotation manifests for tiny-voca-zh."""

import hashlib
import json
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence

from .config import Config
from .text import FINAL_IDS, PHONE_IDS, frontend_fingerprint
from .infer import VOICE_ALIASES


def _canonical_speaker(speaker: str) -> str:
    raw = str(speaker).strip().upper()
    return VOICE_ALIASES.get(raw, raw) if raw else "F1"


def continuous_pitch(pitch, voiced, default=0.0, window=5, tolerance=0.45):
    """Clean a pitch track and make it continuous across unvoiced frames."""
    voiced = voiced > 0.5
    trusted = voiced.clone()
    if int(voiced.sum()) >= 3:
        values = pitch[voiced]
        padded = torch.nn.functional.pad(values[None, None], (window // 2, window // 2), mode="replicate")[0, 0]
        median = padded.unfold(0, window, 1).median(dim=1).values
        trusted[voiced.nonzero().squeeze(1)[(values - median).abs() > tolerance]] = False
    index = trusted.nonzero().squeeze(1)
    if index.numel() == 0:
        return torch.full_like(pitch, default), trusted.float()
    position = torch.arange(pitch.numel())
    right = torch.searchsorted(index, position).clamp(max=index.numel() - 1)
    left = (torch.searchsorted(index, position, right=True) - 1).clamp(min=0)
    a, b = index[left], index[right]
    span = (b - a).clamp(min=1).float()
    weight = ((position - a).float() / span).clamp(0, 1)
    curve = pitch[a] * (1 - weight) + pitch[b] * weight
    return curve, trusted.float()


class AnnotatedDataset:
    """Dataset of annotated Mandarin Chinese utterances."""

    def __init__(self, manifest, config: Config, acoustic_root=None, cache=True, voiced_vowels=True):
        self.manifest = Path(manifest)
        self.config = config
        metadata_path = self.manifest.parent / "annotations.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.root = Path(acoustic_root or metadata.get("acoustic_root", self.manifest.parent))
            self.annotation = metadata.get("fingerprint")
        else:
            self.root = Path(acoustic_root or self.manifest.parent)
            self.annotation = None

        self.rows = [json.loads(line) for line in self.manifest.read_text(encoding="utf-8").split("\n") if line.strip()]
        if not self.rows:
            raise ValueError("empty dataset manifest")

        self.lengths = [r["frames"] for r in self.rows]
        self.speakers = [_canonical_speaker(r.get("speaker", "F1")) for r in self.rows]
        self._cache = {} if cache else None
        self.voiced_vowels = voiced_vowels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self._cache is not None and index in self._cache:
            return self._cache[index]

        row, c = self.rows[index], self.config
        path = (self.root / row["path"]).resolve()
        stored = torch.load(path, map_location="cpu", weights_only=True)
        t = row["frames"]

        pitch, trusted = continuous_pitch(stored["prosody"][:, 0], stored["prosody"][:, 1])
        voiced = stored["prosody"][:, 1]

        if self.voiced_vowels:
            vowel = torch.repeat_interleave(
                torch.tensor([tok in FINAL_IDS for tok in row["tokens"]]),
                torch.tensor(row["durations"])
            )
            voiced = torch.maximum(voiced, vowel.to(voiced.dtype))

        spk = self.speakers[index]
        speaker_idx = c.speakers.index(spk) if spk in c.speakers else 0

        # Discrete tone / stress values strictly within [0, c.num_stress - 1]
        stress_vals = row.get("stress")
        if stress_vals is None:
            stress_vals = row.get("tones", [0] * len(row["tokens"]))
        stress_vals = [min(c.num_stress - 1, max(0, int(s))) for s in stress_vals]

        item = {
            "tokens": torch.tensor(row["tokens"], dtype=torch.long),
            "stress": torch.tensor(stress_vals, dtype=torch.long),
            "tones": torch.tensor(row.get("tones", row.get("stress", [0] * len(row["tokens"]))), dtype=torch.long),
            "durations": torch.tensor(row["durations"], dtype=torch.long),
            "speaker": speaker_idx,
            "wave": stored["wave"],
            "mel": stored["mel"],
            "prosody": torch.stack((
                pitch,
                voiced,
                (stored["prosody"][:, 2] - c.energy_mean) / c.energy_scale
            ), dim=-1),
            "pitch_trusted": trusted,
        }

        if self._cache is not None:
            self._cache[index] = item
        return item


def collate(items, device="cpu"):
    batch = {
        key: pad_sequence([x[key] if key in x else x.get("stress", x.get("tones")) for x in items], batch_first=True).to(device)
        for key in ("tokens", "stress", "tones", "durations", "mel", "prosody", "pitch_trusted", "wave")
    }
    batch["token_lengths"] = torch.tensor([x["tokens"].numel() for x in items], device=device)
    batch["frame_lengths"] = torch.tensor([x["mel"].shape[0] for x in items], device=device)
    batch["speakers"] = torch.tensor([x["speaker"] for x in items], device=device)
    return batch


class BucketSampler:
    """Random batches of similar length under a frame budget with optional speaker balancing."""

    def __init__(self, lengths, frame_budget, max_batch, seed, pool=256, speakers=None):
        self.lengths, self.frame_budget, self.max_batch, self.pool = lengths, frame_budget, max_batch, pool
        self.generator = torch.Generator().manual_seed(seed)
        self.pending = []
        self.speakers = speakers
        if speakers is not None and len(speakers) == len(lengths):
            spk_counts = {}
            for s in speakers:
                spk_counts[s] = spk_counts.get(s, 0) + 1
            if len(spk_counts) > 1:
                weights = torch.tensor([1.0 / spk_counts[s] for s in speakers], dtype=torch.float)
                self.sampling_weights = weights / weights.sum()
            else:
                self.sampling_weights = None
        else:
            self.sampling_weights = None

    def next(self):
        if not self.pending:
            if self.sampling_weights is not None:
                pool_indices = torch.multinomial(
                    self.sampling_weights,
                    num_samples=self.pool,
                    replacement=True,
                    generator=self.generator
                ).tolist()
            else:
                pool_indices = torch.randint(
                    len(self.lengths),
                    (self.pool,),
                    generator=self.generator
                ).tolist()
            indices = sorted(pool_indices, key=lambda i: self.lengths[i])
            batches, current = [], []
            for index in indices:
                if current and (len(current) == self.max_batch or (len(current) + 1) * self.lengths[index] > self.frame_budget):
                    batches.append(current)
                    current = []
                current.append(index)
            batches.append(current)
            self.pending = [batches[i] for i in torch.randperm(len(batches), generator=self.generator).tolist()]
        return self.pending.pop()
    def state(self):
        return {"generator": self.generator.get_state(), "pending": [list(b) for b in self.pending]}

    def load_state(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.pending = [list(b) for b in state["pending"]]


def append(stream, record):
    """Append JSON record to stream."""
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    stream.flush()


def atomic_json(path, data):
    """Save data to JSON atomically."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
