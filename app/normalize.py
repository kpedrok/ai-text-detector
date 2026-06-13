"""Input normalization, applied before any feature extraction.

Counters the cheap adversarial attacks in the wild (and in RAID):
zero-width characters, exotic unicode spacing/quotes via NFKC, and
whitespace games. Cyrillic/Greek homoglyph substitution is NOT fully
neutralized (NFKC does not map confusables) — a documented limitation.
"""

import re
import unicodedata

# Zero-width and invisible formatting characters used to break tokenizers.
_INVISIBLE = re.compile(
    "[​‌‍⁠﻿­᠎‎‏‪-‮⁦-⁩]"
)
_MULTI_SPACE = re.compile(r"[ \t]{2,}")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    text = _MULTI_SPACE.sub(" ", text)
    return text.strip()
