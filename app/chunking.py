"""Sentence segmentation and sliding-window chunking.

Per-sentence detector scores are noisy, so detectors score windows of
consecutive sentences; each sentence's highlight score is the mean of the
windows covering it.
"""

from dataclasses import dataclass, field

import pysbd

_SEGMENTER = pysbd.Segmenter(language="en", clean=False, char_span=True)

WINDOW_SENTENCES = 3
MIN_WINDOW_WORDS = 40


@dataclass
class Sentence:
    text: str
    start: int  # char offset in the original document
    end: int


@dataclass
class Window:
    text: str
    sentence_indices: list[int] = field(default_factory=list)


def split_sentences(text: str) -> list[Sentence]:
    spans = _SEGMENTER.segment(text)
    sentences = []
    for span in spans:
        stripped = span.sent.strip()
        if not stripped:
            continue
        # Recover offsets of the stripped sentence within the original span.
        leading = len(span.sent) - len(span.sent.lstrip())
        start = span.start + leading
        sentences.append(Sentence(text=stripped, start=start, end=start + len(stripped)))
    return sentences


def word_count(text: str) -> int:
    return len(text.split())


def build_windows(
    sentences: list[Sentence],
    window_size: int = WINDOW_SENTENCES,
    min_words: int = MIN_WINDOW_WORDS,
) -> list[Window]:
    """Sliding windows of `window_size` sentences, stride 1.

    Windows shorter than `min_words` are extended with following sentences
    when possible. With fewer sentences than `window_size`, one window holds
    everything.
    """
    if not sentences:
        return []
    if len(sentences) <= window_size:
        return [
            Window(
                text=" ".join(s.text for s in sentences),
                sentence_indices=list(range(len(sentences))),
            )
        ]

    windows: list[Window] = []
    for i in range(len(sentences) - window_size + 1):
        indices = list(range(i, i + window_size))
        # Extend small windows forward so detectors see enough signal.
        while (
            sum(word_count(sentences[j].text) for j in indices) < min_words
            and indices[-1] + 1 < len(sentences)
        ):
            indices.append(indices[-1] + 1)
        windows.append(
            Window(
                text=" ".join(sentences[j].text for j in indices),
                sentence_indices=indices,
            )
        )
    return windows


def sentence_scores_from_windows(
    n_sentences: int, windows: list[Window], window_scores: list[float]
) -> list[float]:
    """Sentence score = mean score of windows containing it."""
    totals = [0.0] * n_sentences
    counts = [0] * n_sentences
    for window, score in zip(windows, window_scores, strict=True):
        for idx in window.sentence_indices:
            totals[idx] += score
            counts[idx] += 1
    return [totals[i] / counts[i] if counts[i] else 0.5 for i in range(n_sentences)]
