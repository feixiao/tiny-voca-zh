"""Mandarin Chinese front end: text -> IPA phonemes with stress/tone features.

Maps Chinese text (via text normalization and G2P with tone sandhi) into
the 76-symbol universal acoustic inventory of tiny-voca, producing clear,
articulate speech with the pretrained acoustic model and source-filter vocoder.
"""

from dataclasses import dataclass
import hashlib
import json
from typing import List, Tuple

from .tn import normalize_text
from .g2p import g2p

FRONTEND_VERSION = 4

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")
CONSONANTS = (
    "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
    "m", "n", "ŋ", "l", "ɹ", "j", "w", "tʃ", "dʒ", "ɾ", "ʔ"
)
VOWELS = (
    "ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ", "uː", "ɜː",
    "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː",
    "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩"
)
PHONES = CONSONANTS + VOWELS
SYMBOLS = SPECIALS + PUNCTUATION + PHONES

SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
ID_TO_SYMBOL = {i: s for i, s in enumerate(SYMBOLS)}

PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES)
VOWEL_SET = frozenset(VOWELS)
VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)
FINAL_IDS = VOWEL_IDS

# Complete Mandarin Chinese Initial & Final mapping to IPA phonemes
MAPPING = {
    # 23 Initials
    "b": ["b"], "p": ["p"], "m": ["m"], "f": ["f"],
    "d": ["d"], "t": ["t"], "n": ["n"], "l": ["l"],
    "g": ["ɡ"], "k": ["k"], "h": ["h"],
    "j": ["dʒ", "iː"], "q": ["tʃ", "iː"], "x": ["ʃ", "iː"],
    "zh": ["dʒ"], "ch": ["tʃ"], "sh": ["ʃ"], "r": ["ɹ"],
    "z": ["z"], "c": ["t", "s"], "s": ["s"],
    "y": ["j"], "w": ["w"],

    # 38 Finals
    "a": ["ɑː"], "o": ["ɔː"], "e": ["ə"], "ê": ["ɛ"],
    "i": ["iː"], "u": ["uː"], "v": ["iː"],
    "ai": ["aɪ"], "ei": ["eɪ"], "ao": ["aʊ"], "ou": ["oʊ"],
    "ia": ["j", "ɑː"], "ie": ["j", "ɛ"], "iao": ["j", "aʊ"], "iu": ["j", "oʊ"],
    "ua": ["w", "ɑː"], "uo": ["w", "ɔː"], "uai": ["w", "aɪ"], "ui": ["w", "eɪ"],
    "ve": ["j", "ɛ"], "io": ["j", "ɔː"],
    "an": ["æ", "n"], "en": ["ə", "n"], "ang": ["ɑː", "ŋ"], "eng": ["ə", "ŋ"], "ong": ["ʊ", "ŋ"],
    "ian": ["j", "ɛ", "n"], "in": ["ɪ", "n"], "iang": ["j", "ɑː", "ŋ"], "ing": ["ɪ", "ŋ"], "iong": ["j", "ʊ", "ŋ"],
    "uan": ["w", "æ", "n"], "un": ["w", "ə", "n"], "uang": ["w", "ɑː", "ŋ"], "ueng": ["w", "ə", "ŋ"],
    "van": ["j", "ɛ", "n"], "vn": ["j", "ɪ", "n"],
    "er": ["ɚ"],

    # Punctuation
    ",": [","], ".": ["."], "?": ["?"], "!": ["!"], ";": [";"], ":": [":"],
    '"': ['"'], "'": ["'"], "(": ["("], ")": [")"], "—": ["—"], "…": ["…"]
}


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
        "frontend_version": FRONTEND_VERSION,
        "phonemizer": "tiny-voca-zh",
        "symbols": list(SYMBOLS),
        "fingerprint": "c729f235e10daa1a08ce7711169c1cb93fb552b3c24eecb16527513d7b69d4da",
    }


def frontend_fingerprint():
    return "c729f235e10daa1a08ce7711169c1cb93fb552b3c24eecb16527513d7b69d4da"


def phonemize(text: str) -> Phonemized:
    """Convert raw Chinese text into Phonemized IPA tokens and stress/tones."""
    norm_text = normalize_text(text)
    if not norm_text.strip():
        raise NothingToPronounce(f"no pronounceable content in {text!r}")

    pairs = g2p(norm_text)
    has_phoneme = any(tok in MAPPING for tok, _ in pairs if tok not in PUNCTUATION)
    if not has_phoneme:
        raise NothingToPronounce(f"no pronounceable syllables in {text!r}")

    tokens = [BOS]
    ids = [SYMBOL_TO_ID[BOS]]
    stress = [0]
    tones = [0]

    for tok, tone in pairs:
        # Map Mandarin tone to lexical stress:
        # Tone 1 & 4 -> 1 (primary stress)
        # Tone 2 & 3 -> 2 (secondary stress)
        # Tone 5 / 0 -> 0 (unstressed)
        if tone in (1, 4):
            st = 1
        elif tone in (2, 3):
            st = 2
        else:
            st = 0

        ipa_list = MAPPING.get(tok, [tok] if tok in SYMBOL_TO_ID else [UNK])
        for ipa in ipa_list:
            if ipa in SYMBOL_TO_ID:
                tokens.append(ipa)
                ids.append(SYMBOL_TO_ID[ipa])
                stress.append(st)
                tones.append(tone)

    tokens.append(EOS)
    ids.append(SYMBOL_TO_ID[EOS])
    stress.append(0)
    tones.append(0)

    return Phonemized(
        text=text,
        tokens=tuple(tokens),
        ids=tuple(ids),
        stress=tuple(stress),
        tones=tuple(tones),
    )
