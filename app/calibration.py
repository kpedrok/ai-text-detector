"""Calibration artifact: turns raw detector features into a calibrated probability.

The artifact is a versioned JSON file (never pickle) produced by
scripts/fit_calibration.py: a standard scaler + logistic-regression weights
(multi-feature Platt scaling), band thresholds tuned for a target false-positive
rate, and an empirical-error table used to report confidence intervals.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

BAND_LIKELY_HUMAN = "likely_human"
BAND_UNCERTAIN = "uncertain"
BAND_LIKELY_AI = "likely_ai"
BAND_INSUFFICIENT = "insufficient_text"


@dataclass
class CalibrationArtifact:
    version: str
    binoculars_profile: str
    classifier_model: str
    feature_names: list[str]
    scaler_mean: list[float]
    scaler_scale: list[float]
    coef: list[float]
    intercept: float
    threshold_human: float  # p below this => likely_human
    threshold_ai: float  # p above this => likely_ai (tuned for target FPR)
    # Empirical |p - y| error per (length bucket x probability bucket).
    ci_length_buckets: list[int]  # upper word-count edges; last bucket is open
    ci_prob_buckets: list[float]  # upper probability edges; last bucket is open
    ci_errors: list[list[float]]
    global_error: float
    metrics: dict
    provenance: dict

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationArtifact":
        with open(path) as f:
            return cls(**json.load(f))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    def predict_proba(self, features: dict[str, float]) -> float:
        z = self.intercept
        for name, mean, scale, w in zip(
            self.feature_names, self.scaler_mean, self.scaler_scale, self.coef, strict=True
        ):
            value = features.get(name, mean)
            if not math.isfinite(value):
                value = mean
            z += w * (value - mean) / (scale or 1.0)
        return 1.0 / (1.0 + math.exp(-z))

    def band(self, p: float) -> str:
        if p < self.threshold_human:
            return BAND_LIKELY_HUMAN
        if p > self.threshold_ai:
            return BAND_LIKELY_AI
        return BAND_UNCERTAIN

    def _bucket(self, edges: list, value: float) -> int:
        for i, edge in enumerate(edges):
            if value <= edge:
                return i
        return len(edges)

    def confidence_interval(
        self, p: float, word_count: int, widen: float = 0.0
    ) -> tuple[float, float]:
        """[p_low, p_high] from dev-set empirical error for this length/score bucket."""
        li = self._bucket(self.ci_length_buckets, word_count)
        pi = self._bucket(self.ci_prob_buckets, p)
        try:
            error = self.ci_errors[li][pi]
        except IndexError:
            error = self.global_error
        if not math.isfinite(error) or error < 0:
            error = self.global_error
        error += widen
        return (max(0.0, p - error), min(1.0, p + error))
