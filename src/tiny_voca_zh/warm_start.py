"""Compatibility-preserving warm start from the legacy IPA checkpoint."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from .text import SYMBOL_TO_ID


# Legacy v4 frontend's Mandarin-to-IPA decomposition. Multiple IPA symbols are
# averaged to seed one native Mandarin token embedding.
LEGACY_IPA_SOURCES: dict[str, tuple[str, ...]] = {
    "b": ("b",), "p": ("p",), "m": ("m",), "f": ("f",),
    "d": ("d",), "t": ("t",), "n": ("n",), "l": ("l",),
    "g": ("ɡ",), "k": ("k",), "h": ("h",),
    "j": ("dʒ", "iː"), "q": ("tʃ", "iː"), "x": ("ʃ", "iː"),
    "zh": ("dʒ",), "ch": ("tʃ",), "sh": ("ʃ",), "r": ("ɹ",),
    "z": ("z",), "c": ("t", "s"), "s": ("s",), "y": ("j",), "w": ("w",),
    "a": ("ɑː",), "o": ("ɔː",), "e": ("ə",), "ê": ("ɛ",),
    "i": ("iː",), "u": ("uː",), "v": ("iː",),
    "ai": ("aɪ",), "ei": ("eɪ",), "ao": ("aʊ",), "ou": ("oʊ",),
    "ia": ("j", "ɑː"), "ie": ("j", "ɛ"), "iao": ("j", "aʊ"), "iu": ("j", "oʊ"),
    "ua": ("w", "ɑː"), "uo": ("w", "ɔː"), "uai": ("w", "aɪ"), "ui": ("w", "eɪ"),
    "ve": ("j", "ɛ"), "io": ("j", "ɔː"),
    "an": ("æ", "n"), "en": ("ə", "n"), "ang": ("ɑː", "ŋ"), "eng": ("ə", "ŋ"), "ong": ("ʊ", "ŋ"),
    "ian": ("j", "ɛ", "n"), "in": ("ɪ", "n"), "iang": ("j", "ɑː", "ŋ"), "ing": ("ɪ", "ŋ"), "iong": ("j", "ʊ", "ŋ"),
    "uan": ("w", "æ", "n"), "un": ("w", "ə", "n"), "uang": ("w", "ɑː", "ŋ"), "ueng": ("w", "ə", "ŋ"),
    "van": ("j", "ɛ", "n"), "vn": ("j", "ɪ", "n"), "er": ("ɚ",),
    # The legacy Mandarin frontend omitted these two apical-vowel mappings.
    "ir": ("ᵻ",), "iz": ("ᵻ",),
}

LEGACY_TONE_ROWS = (0, 1, 2, 2, 1, 0)
SPEAKER_TRANSFER = {"F1": "F2", "M1": "M2", "F2": "F2", "F3": "F2", "M2": "M2"}
_EXCLUDED_EMBEDDINGS = {"tokens.weight", "stress.weight", "voices.weight", "frame_voices.weight"}


@dataclass(frozen=True)
class WarmStartReport:
    copied_tensors: int
    copied_parameters: int
    token_rows: int
    source: str


def _checkpoint_state(checkpoint: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint model state must be a mapping")
    return state


def _legacy_symbols(checkpoint: Mapping[str, Any]) -> Mapping[str, int]:
    frontend = checkpoint.get("frontend")
    if not isinstance(frontend, Mapping) or not isinstance(frontend.get("symbols"), list):
        raise ValueError("legacy warm-start checkpoint must include frontend.symbols")
    return {symbol: index for index, symbol in enumerate(frontend["symbols"])}


def _copy_compatible_tensors(model: torch.nn.Module, state: Mapping[str, torch.Tensor]) -> tuple[int, int]:
    target = model.state_dict()
    compatible = {
        name: value
        for name, value in state.items()
        if name not in _EXCLUDED_EMBEDDINGS and name in target and target[name].shape == value.shape
    }
    model.load_state_dict(compatible, strict=False)
    return len(compatible), sum(value.numel() for value in compatible.values())


def _seed_token_embeddings(model: torch.nn.Module, state: Mapping[str, torch.Tensor], legacy_ids: Mapping[str, int]) -> int:
    source = state.get("tokens.weight")
    if source is None:
        raise ValueError("legacy warm-start checkpoint has no tokens.weight")
    seeded = 0
    with torch.no_grad():
        for token, target_id in SYMBOL_TO_ID.items():
            ipa = LEGACY_IPA_SOURCES.get(token, (token,))
            source_ids = [legacy_ids[symbol] for symbol in ipa if symbol in legacy_ids]
            if source_ids:
                model.tokens.weight[target_id].copy_(source[source_ids].mean(0))
                seeded += 1
    return seeded


def _seed_tones_and_speakers(model: torch.nn.Module, state: Mapping[str, torch.Tensor], checkpoint: Mapping[str, Any]) -> None:
    source_stress = state.get("stress.weight")
    source_voices = state.get("voices.weight")
    source_frame_voices = state.get("frame_voices.weight")
    config = checkpoint.get("config", {})
    legacy_speakers = tuple(config.get("speakers", ())) if isinstance(config, Mapping) else ()
    if source_stress is None or source_voices is None or source_frame_voices is None:
        raise ValueError("legacy warm-start checkpoint is missing an embedding table")
    if len(source_stress) < max(LEGACY_TONE_ROWS) + 1:
        raise ValueError("legacy warm-start checkpoint does not have three stress rows")
    if not legacy_speakers:
        raise ValueError("legacy warm-start checkpoint must include config.speakers")

    with torch.no_grad():
        for tone, legacy_tone in enumerate(LEGACY_TONE_ROWS):
            model.stress.weight[tone].copy_(source_stress[legacy_tone])
        for target_id, speaker in enumerate(model.config.speakers):
            source_name = SPEAKER_TRANSFER.get(speaker)
            if source_name not in legacy_speakers:
                raise ValueError(f"legacy warm-start checkpoint has no {source_name} speaker")
            source_id = legacy_speakers.index(source_name)
            model.voices.weight[target_id].copy_(source_voices[source_id])
            model.frame_voices.weight[target_id].copy_(source_frame_voices[source_id])


def apply_legacy_warm_start(model: torch.nn.Module, checkpoint: Mapping[str, Any], source: str = "checkpoint") -> WarmStartReport:
    """Load compatible legacy weights and deterministically seed changed embeddings."""
    state = _checkpoint_state(checkpoint)
    legacy_ids = _legacy_symbols(checkpoint)
    copied_tensors, copied_parameters = _copy_compatible_tensors(model, state)
    token_rows = _seed_token_embeddings(model, state, legacy_ids)
    _seed_tones_and_speakers(model, state, checkpoint)
    return WarmStartReport(copied_tensors, copied_parameters, token_rows, source)


def load_legacy_warm_start(model: torch.nn.Module, checkpoint_path: str | Path) -> WarmStartReport:
    """Load a legacy checkpoint from disk into ``model``."""
    path = Path(checkpoint_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return apply_legacy_warm_start(model, checkpoint, str(path))


def set_vocoder_trainable(model: torch.nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze only the inherited SourceFilter vocoder."""
    model.vocoder.requires_grad_(trainable)
