"""Stylometric features: cheap, weight-free auxiliary signals.

Weak alone, but they help the calibrated combiner — especially on short
texts — and cost microseconds.
"""

import math
import re
import string
from statistics import mean, pvariance

from app.chunking import Sentence, Window, split_sentences

# Minimal English stopword list (no NLTK download dependency).
STOPWORDS = frozenset([
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "nor", "so",
    "yet", "of", "in", "on", "at", "by", "to", "from", "with", "about", "as", "into",
    "through", "during", "before", "after", "above", "below", "up", "down", "out",
    "off", "over", "under", "again", "further", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "not", "only", "own", "same", "than", "too",
    "very", "can", "will", "just", "should", "now", "is", "am", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "having", "do", "does", "did",
    "doing", "this", "that", "these", "those", "i", "you", "he", "she", "it", "we",
    "they", "me", "him", "her", "us", "them", "my", "your", "his", "its", "our",
    "their", "what", "which", "who", "whom",
])

_WORD_RE = re.compile(r"[A-Za-z']+")


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def type_token_ratio(words: list[str]) -> float:
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def mtld(words: list[str], ttr_threshold: float = 0.72) -> float:
    """Measure of Textual Lexical Diversity (bidirectional mean)."""
    if len(words) < 10:
        return float(len(set(words)))

    def _mtld_pass(seq: list[str]) -> float:
        factors = 0.0
        types: set[str] = set()
        token_count = 0
        for w in seq:
            token_count += 1
            types.add(w)
            ttr = len(types) / token_count
            if ttr <= ttr_threshold:
                factors += 1
                types = set()
                token_count = 0
        if token_count > 0:
            ttr = len(types) / token_count
            factors += (1 - ttr) / (1 - ttr_threshold)
        return len(seq) / factors if factors > 0 else float(len(seq))

    return (_mtld_pass(words) + _mtld_pass(words[::-1])) / 2


def extract_features(text: str, sentences: list[Sentence] | None = None) -> dict[str, float]:
    sentences = sentences if sentences is not None else split_sentences(text)
    words = _words(text)
    n_words = len(words)
    sent_lengths = [len(_words(s.text)) for s in sentences] or [0]

    punct_per_sentence = [
        sum(ch in string.punctuation for ch in s.text) for s in sentences
    ] or [0]

    stopword_ratio = (
        sum(w in STOPWORDS for w in words) / n_words if n_words else 0.0
    )
    mean_word_len = mean(len(w) for w in words) if words else 0.0

    return {
        "sent_len_mean": mean(sent_lengths),
        # Burstiness: human writing varies sentence length more than AI text.
        "sent_len_var": pvariance(sent_lengths) if len(sent_lengths) > 1 else 0.0,
        "punct_var": pvariance(punct_per_sentence) if len(punct_per_sentence) > 1 else 0.0,
        "ttr": type_token_ratio(words),
        "mtld": mtld(words),
        "stopword_ratio": stopword_ratio,
        "mean_word_len": mean_word_len,
        "log_word_count": math.log(max(n_words, 1)),
    }


class StylometryDetector:
    name = "stylometry"

    def score_windows(self, windows: list[Window]) -> list[dict[str, float]]:
        return [extract_features(w.text) for w in windows]

    def score_document(self, text: str) -> dict[str, float]:
        return extract_features(text)
