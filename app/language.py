"""Language gate: v1 scores English text only.

Calibration data is English; scoring other languages would produce
confident nonsense, so non-English input is rejected with 422.
"""

from functools import lru_cache

from lingua import Language, LanguageDetectorBuilder

# A small candidate set keeps lingua's memory and latency low while still
# distinguishing English from the languages most likely to be submitted.
_CANDIDATES = [
    Language.ENGLISH,
    Language.SPANISH,
    Language.FRENCH,
    Language.GERMAN,
    Language.PORTUGUESE,
    Language.ITALIAN,
    Language.DUTCH,
    Language.RUSSIAN,
    Language.CHINESE,
    Language.JAPANESE,
    Language.KOREAN,
    Language.ARABIC,
    Language.HINDI,
]


@lru_cache(maxsize=1)
def _detector():
    return LanguageDetectorBuilder.from_languages(*_CANDIDATES).build()


def is_english(text: str) -> bool:
    detected = _detector().detect_language_of(text)
    return detected == Language.ENGLISH
