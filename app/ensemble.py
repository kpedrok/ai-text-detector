"""Orchestrates detectors -> feature vector -> calibrated probability.

The same feature-extraction code path is used by the API and by
scripts/fit_calibration.py / scripts/evaluate.py, so offline metrics
describe exactly what the endpoint serves.
"""

import logging
from dataclasses import dataclass, field

from app.calibration import BAND_INSUFFICIENT, CalibrationArtifact
from app.chunking import (
    Sentence,
    build_windows,
    sentence_scores_from_windows,
    split_sentences,
    word_count,
)
from app.config import BINOCULARS_PAIRS, Settings
from app.detectors.stylometry import StylometryDetector, extract_features

logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "binoculars_score",
    "mean_log_rank",
    "classifier_prob",
    "sent_len_var",
    "mtld",
    "stopword_ratio",
    "log_word_count",
]


def batch_extract_features(
    binoculars, classifier, texts: list[str], batch_size: int = 8
) -> list[dict[str, float]]:
    """Document-level features for many texts, batching model forwards.

    Used by fit_calibration.py / evaluate.py so offline metrics share the
    API's exact feature code path.
    """
    from app.chunking import Window
    from app.normalize import normalize_text

    texts = [normalize_text(t) for t in texts]
    results: list[dict[str, float]] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        windows = [Window(text=t) for t in chunk]
        bin_feats = binoculars.score_windows(windows)
        cls_feats = classifier.score_windows(windows)
        for text, b, c in zip(chunk, bin_feats, cls_feats, strict=True):
            results.append({**b, **c, **extract_features(text)})
    return results


@dataclass
class SentenceScore:
    text: str
    start: int
    end: int
    ai_probability: float
    band: str


@dataclass
class DetectionResult:
    ai_probability: float
    confidence_interval: tuple[float, float]
    band: str
    confidence: str  # "normal" | "low"
    word_count: int
    sentences: list[SentenceScore] = field(default_factory=list)


class Ensemble:
    def __init__(
        self,
        binoculars,
        classifier,
        stylometry: StylometryDetector,
        calibration: CalibrationArtifact,
        settings: Settings,
    ) -> None:
        self.binoculars = binoculars
        self.classifier = classifier
        self.stylometry = stylometry
        self.calibration = calibration
        self.settings = settings

    @classmethod
    def load(cls, settings: Settings) -> "Ensemble":
        from app.detectors.binoculars import BinocularsDetector
        from app.detectors.classifier import ClassifierDetector

        return cls(
            binoculars=BinocularsDetector.load(settings),
            classifier=ClassifierDetector.load(settings),
            stylometry=StylometryDetector(),
            calibration=CalibrationArtifact.load(settings.calibration_path),
            settings=settings,
        )

    def model_versions(self) -> dict[str, str]:
        observer_id, performer_id = BINOCULARS_PAIRS[self.settings.binoculars_profile]
        classifier = self.settings.classifier_model
        if self.settings.classifier_revision:
            classifier += f"@{self.settings.classifier_revision[:12]}"
        return {
            "ensemble": "v1",
            "calibration": self.calibration.version,
            "binoculars_profile": self.settings.binoculars_profile.value,
            "binoculars_models": f"{observer_id} / {performer_id}",
            "classifier": classifier,
        }

    def extract_document_features(
        self, text: str, sentences: list[Sentence] | None = None
    ) -> dict[str, float]:
        features: dict[str, float] = {}
        features.update(self.binoculars.score_document(text))
        features.update(self.classifier.score_document(text))
        features.update(extract_features(text, sentences))
        return features  # same keys as batch_extract_features

    def detect(self, text: str, include_sentences: bool = True) -> DetectionResult:
        from app.normalize import normalize_text

        text = normalize_text(text)
        sentences = split_sentences(text)
        n_words = word_count(text)

        if n_words < self.settings.min_words:
            return DetectionResult(
                ai_probability=0.5,
                confidence_interval=(0.0, 1.0),
                band=BAND_INSUFFICIENT,
                confidence="low",
                word_count=n_words,
            )

        low_confidence = n_words < self.settings.low_confidence_words

        features = self.extract_document_features(text, sentences)
        p = self.calibration.predict_proba(features)
        ci = self.calibration.confidence_interval(
            p, n_words, widen=0.1 if low_confidence else 0.0
        )

        sentence_scores: list[SentenceScore] = []
        if include_sentences and len(sentences) > 1:
            sentence_scores = self._score_sentences(sentences)

        return DetectionResult(
            ai_probability=round(p, 4),
            confidence_interval=(round(ci[0], 4), round(ci[1], 4)),
            band=self.calibration.band(p),
            confidence="low" if low_confidence else "normal",
            word_count=n_words,
            sentences=sentence_scores,
        )

    def _score_sentences(self, sentences: list[Sentence]) -> list[SentenceScore]:
        """Window-level probabilities mapped back onto sentences for highlights.

        The calibrator was fit at document level; applied to windows it is an
        approximation — good for *relative* highlighting, which is why the API
        labels these scores as highlights rather than per-sentence verdicts.
        """
        windows = build_windows(sentences)
        bin_features = self.binoculars.score_windows(windows)
        cls_features = self.classifier.score_windows(windows)
        sty_features = self.stylometry.score_windows(windows)

        window_probs = []
        for b, c, s in zip(bin_features, cls_features, sty_features, strict=True):
            merged = {**b, **c, **s}
            window_probs.append(self.calibration.predict_proba(merged))

        per_sentence = sentence_scores_from_windows(len(sentences), windows, window_probs)
        return [
            SentenceScore(
                text=s.text,
                start=s.start,
                end=s.end,
                ai_probability=round(p, 4),
                band=self.calibration.band(p),
            )
            for s, p in zip(sentences, per_sentence, strict=True)
        ]
