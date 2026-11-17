"""Mandarin Chinese front end: text -> native Chinese phonemes with 6-tone features.

Tokens:
- 5 Specials: <pad>, <bos>, <eos>, <sp>, <unk>
- 12 Punctuation: , . ? ! ; : " ' ( ) — …
- 23 Initials (声母): b, p, m, f, d, t, n, l, g, k, h, j, q, x, zh, ch, sh, r, z, c, s, y, w
- 40 Finals (韵母): a, o, e, ê, i, u, v, ai, ei, ao, ou, ia, ie, iao, iu, ua, uo, uai, ui, ve, io, an, en, ang, eng, ong, ian, in, iang, ing, iong, uan, un, uang, ueng, van, vn, er, ir, iz
Total symbols: 80.

Tones (0-5 mapped to stress embedding):
- 0: None / Punctuation / Specials
- 1: 阴平 (55, high-level)
- 2: 阳平 (35, mid-rising)
- 3: 上声 (214, low-dipping)
- 4: 去声 (51, high-falling)
- 5: 轻声 (neutral tone)
"""

from dataclasses import dataclass
import hashlib
import json
from typing import List, Tuple

from .tn import normalize_text
from .g2p import g2p, INITIALS, FINALS

FRONTEND_VERSION = 5

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")
CONSONANTS = INITIALS
VOWELS = FINALS
PHONES = CONSONANTS + VOWELS
SYMBOLS = SPECIALS + PUNCTUATION + PHONES

SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
ID_TO_SYMBOL = {i: s for i, s in enumerate(SYMBOLS)}

PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES)
VOWEL_SET = frozenset(VOWELS)
VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)
FINAL_IDS = VOWEL_IDS
CONSONANT_SET = frozenset(CONSONANTS)
CONSONANT_IDS = frozenset(SYMBOL_TO_ID[c] for c in CONSONANTS)


class NothingToPronounce(ValueError):
    """The text contains no pronounceable Chinese characters."""


@dataclass(frozen=True)
class Phonemized:
    text: str
    tokens: Tuple[str, ...]
    ids: Tuple[int, ...]
    stress: Tuple[int, ...]
    tones: Tuple[int, ...]

    def __len__(self):
        return len(self.ids)


def frontend_identity():
    return {
        "language": "zh",
        "frontend_version": FRONTEND_VERSION,
        "phonemizer": "tiny-voca-zh",
        "symbols": list(SYMBOLS),
        "vocab_size": len(SYMBOLS),
        "num_tones": 6,
    }


def frontend_fingerprint():
    return hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True).encode()).hexdigest()


def phonemize(text: str) -> Phonemized:
    """Convert raw Chinese text into Phonemized native Chinese tokens and 6-tone features."""
    norm_text = normalize_text(text)
    if not norm_text.strip():
        raise NothingToPronounce(f"no pronounceable content in {text!r}")

    pairs = g2p(norm_text)
    has_phoneme = any(tok in PHONE_SET for tok, _ in pairs)
    if not has_phoneme:
        raise NothingToPronounce(f"no pronounceable syllables in {text!r}")

    tokens = [BOS]
    ids = [SYMBOL_TO_ID[BOS]]
    tones = [0]

    for tok, tone in pairs:
        # Punctuation or special symbols
        if tok in PUNCTUATION:
            tokens.append(tok)
            ids.append(SYMBOL_TO_ID[tok])
            tones.append(0)
        elif tok in SYMBOL_TO_ID:
            tokens.append(tok)
            ids.append(SYMBOL_TO_ID[tok])
            tones.append(max(0, min(int(tone), 5)))
        else:
            tokens.append(UNK)
            ids.append(SYMBOL_TO_ID[UNK])
            tones.append(max(0, min(int(tone), 5)))

    tokens.append(EOS)
    ids.append(SYMBOL_TO_ID[EOS])
    tones.append(0)

    # In tiny-voca architecture, 'stress' is the discrete prosodic feature fed to self.stress()
    return Phonemized(
        text=text,
        tokens=tuple(tokens),
        ids=tuple(ids),
        stress=tuple(tones),
        tones=tuple(tones),
    )
