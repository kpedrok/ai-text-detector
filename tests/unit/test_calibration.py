import math

from app.calibration import (
    BAND_LIKELY_AI,
    BAND_LIKELY_HUMAN,
    BAND_UNCERTAIN,
    CalibrationArtifact,
)
from tests.fixtures import make_calibration


def test_artifact_json_round_trip(tmp_path):
    artifact = make_calibration()
    path = tmp_path / "calibration.json"
    artifact.save(path)
    loaded = CalibrationArtifact.load(path)
    assert loaded == artifact


def test_predict_proba_matches_hand_computation():
    artifact = make_calibration()
    # Only classifier_prob has weight 4, centered at 0.5.
    features = {name: 0.0 for name in artifact.feature_names}
    features["classifier_prob"] = 0.75
    features["binoculars_score"] = 1.0  # at scaler mean -> contributes 0
    features["mean_log_rank"] = 1.5
    expected = 1 / (1 + math.exp(-4 * 0.25))
    assert math.isclose(artifact.predict_proba(features), expected, rel_tol=1e-9)


def test_predict_proba_is_monotonic_in_classifier_prob():
    artifact = make_calibration()
    probs = []
    for clf in [0.1, 0.3, 0.5, 0.7, 0.9]:
        features = {name: 0.0 for name in artifact.feature_names}
        features.update(
            {"classifier_prob": clf, "binoculars_score": 1.0, "mean_log_rank": 1.5}
        )
        probs.append(artifact.predict_proba(features))
    assert probs == sorted(probs)


def test_missing_or_nonfinite_features_fall_back_to_mean():
    artifact = make_calibration()
    assert artifact.predict_proba({}) == 0.5  # all features at mean -> z = 0
    assert artifact.predict_proba({"classifier_prob": float("nan")}) == 0.5


def test_bands():
    artifact = make_calibration()
    assert artifact.band(0.1) == BAND_LIKELY_HUMAN
    assert artifact.band(0.25) == BAND_UNCERTAIN
    assert artifact.band(0.5) == BAND_UNCERTAIN
    assert artifact.band(0.81) == BAND_LIKELY_AI


def test_confidence_interval_clamped_and_widened():
    artifact = make_calibration()
    lo, hi = artifact.confidence_interval(0.95, word_count=500)
    assert 0.0 <= lo < 0.95 < hi <= 1.0
    lo_w, hi_w = artifact.confidence_interval(0.95, word_count=100, widen=0.1)
    assert lo_w < lo and hi_w >= hi
