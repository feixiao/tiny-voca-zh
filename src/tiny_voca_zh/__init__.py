"""tiny-voca-zh: Ultra-lightweight Mandarin Chinese Text-to-Speech."""

from .config import Config
from .model import TinyVocaZh
from .text import phonemize, SYMBOLS, Phonemized
from .infer import speak, speak_text, speak_stream, load_model, AVAILABLE_VOICES
from .export import export

__version__ = "0.1.0"
__all__ = [
    "Config",
    "TinyVocaZh",
    "phonemize",
    "SYMBOLS",
    "Phonemized",
    "speak",
    "speak_text",
    "speak_stream",
    "load_model",
    "AVAILABLE_VOICES",
    "export",
]
