import math

from app.detectors.stylometry import (
    StylometryDetector,
    extract_features,
    mtld,
    type_token_ratio,
)

UNIFORM = (
    "The cat sat on the mat today. The dog sat on the rug today. "
    "The bird sat on the tree today. The fish swam in the bowl today."
)
BURSTY = (
    "No. The committee, after deliberating for what felt like an eternity over "
    "procedural minutiae nobody cared about, finally voted. Done. It passed with "
    "a narrow margin that surprised every observer in the room that day."
)


def test_type_token_ratio():
    assert type_token_ratio(["a", "b", "a", "b"]) == 0.5
    assert type_token_ratio([]) == 0.0


def test_mtld_higher_for_diverse_text():
    repetitive = ["word"] * 100
    diverse = [f"word{i}" for i in range(100)]
    assert mtld(diverse) > mtld(repetitive)


def test_burstiness_separates_uniform_from_bursty():
    uniform = extract_features(UNIFORM)
    bursty = extract_features(BURSTY)
    assert bursty["sent_len_var"] > uniform["sent_len_var"]


def test_log_word_count():
    features = extract_features("one two three four")
    assert features["log_word_count"] == math.log(4)


def test_feature_keys_stable():
    features = extract_features(UNIFORM)
    assert set(features) == {
        "sent_len_mean",
        "sent_len_var",
        "punct_var",
        "ttr",
        "mtld",
        "stopword_ratio",
        "mean_word_len",
        "log_word_count",
    }


def test_detector_protocol():
    detector = StylometryDetector()
    doc = detector.score_document(UNIFORM)
    assert 0 < doc["stopword_ratio"] < 1


def test_empty_text_does_not_crash():
    features = extract_features("")
    assert features["log_word_count"] == 0.0
    assert features["ttr"] == 0.0
