"""Mandarin Chinese front end: text -> phoneme tokens with tone features.

Tokens:
- Specials: <pad>, <bos>, <eos>, <sp>, <unk>
- Punctuation: , . ? ! ; : " ' ( ) — …
- Initials (声母): 23 consonants
- Finals (韵母): 38 vowels / finals
Total: 78 symbols.

Tones (声调):
0: none (punctuation/specials)
1: 阴平 (55)
2: 阳平 (35)
3: 上声 (214)
4: 去声 (51)
5: 轻声 (neutral tone)
"""

from dataclasses import dataclass
import hashlib
import json
from typing import List, Tuple

from .tn import normalize_text
from .g2p import g2p, INITIALS, FINALS

FRONTEND_VERSION = 1

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")
PHONES = INITIALS + FINALS
SYMBOLS = SPECIALS + PUNCTUATION + PHONES

SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
ID_TO_SYMBOL = {i: s for i, s in enumerate(SYMBOLS)}

PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES)
INITIAL_SET = frozenset(INITIALS)
INITIAL_IDS = frozenset(SYMBOL_TO_ID[p] for p in INITIALS)
FINAL_SET = frozenset(FINALS)
FINAL_IDS = frozenset(SYMBOL_TO_ID[p] for p in FINALS)
# Finals carry the voiced nucleus of each syllable
VOWELS = FINALS


class NothingToPronounce(ValueError):
    """The text contains no pronounceable Chinese characters."""


@dataclass(frozen=True)
class Phonemized:
    text: str
    tokens: Tuple[str, ...]
    ids: Tuple[int, ...]
    tones: Tuple[int, ...]

    def __len__(self):
        return len(self.ids)

    # For API compatibility with tiny-voca's `phones.stress`
    @property
    def stress(self):
        return self.tones


def frontend_identity():
    return {
        "language": "zh",
        "version": FRONTEND_VERSION,
        "symbols_count": len(SYMBOLS),
        "symbols": list(SYMBOLS),
    }


def frontend_fingerprint():
    return hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True).encode()).hexdigest()


def phonemize(text: str) -> Phonemized:
    """Convert raw Chinese text into a Phonemized object with tokens, IDs, and tones."""
    norm_text = normalize_text(text)
    if not norm_text.strip():
        raise NothingToPronounce(f"no pronounceable content in {text!r}")

    pairs = g2p(norm_text)
    # Check if there is at least one phoneme (not just punctuation)
    has_phoneme = any(token in PHONE_SET for token, _ in pairs)
    if not has_phoneme:
        raise NothingToPronounce(f"no pronounceable syllables in {text!r}")

    tokens = [BOS]
    ids = [SYMBOL_TO_ID[BOS]]
    tones = [0]

    for token, tone in pairs:
        if token in SYMBOL_TO_ID:
            tokens.append(token)
            ids.append(SYMBOL_TO_ID[token])
            tones.append(tone)
        else:
            # Fallback for unknown character or symbol
            tokens.append(UNK)
            ids.append(SYMBOL_TO_ID[UNK])
            tones.append(tone)

    tokens.append(EOS)
    ids.append(SYMBOL_TO_ID[EOS])
    tones.append(0)

    return Phonemized(
        text=text,
        tokens=tuple(tokens),
        ids=tuple(ids),
        tones=tuple(tones),
    )
