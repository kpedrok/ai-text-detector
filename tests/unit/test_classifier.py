import math

import torch

from app.chunking import Window
from app.detectors.classifier import ClassifierDetector


class FakeBatch(dict):
    @property
    def input_ids(self):
        return self["input_ids"]

    @property
    def attention_mask(self):
        return self["attention_mask"]

    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        n = len(texts)
        return FakeBatch(
            input_ids=torch.zeros(n, 4, dtype=torch.long),
            attention_mask=torch.ones(n, 4, dtype=torch.long),
        )


class FakeModel:
    """Returns a fixed logit per row."""

    def __init__(self, logits: list[float]):
        self.logits = logits

    def __call__(self, input_ids, attention_mask):
        n = input_ids.shape[0]
        return torch.tensor(self.logits[:n]).unsqueeze(-1)


def make_detector(logits: list[float]) -> ClassifierDetector:
    return ClassifierDetector(FakeModel(logits), FakeTokenizer(), device="cpu")


def test_probability_is_sigmoid_of_logit():
    detector = make_detector([0.0])
    assert math.isclose(detector.score_document("x")["classifier_prob"], 0.5, rel_tol=1e-6)

    detector = make_detector([4.0])
    expected = 1 / (1 + math.exp(-4.0))
    assert math.isclose(detector.score_document("x")["classifier_prob"], expected, rel_tol=1e-5)


def test_score_windows_returns_one_dict_per_window():
    detector = make_detector([-2.0, 2.0])
    windows = [Window(text="a", sentence_indices=[0]), Window(text="b", sentence_indices=[1])]
    results = detector.score_windows(windows)
    assert len(results) == 2
    assert results[0]["classifier_prob"] < 0.5 < results[1]["classifier_prob"]


def test_empty_windows():
    assert make_detector([]).score_windows([]) == []
