import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from app.chunking import Window
from app.detectors.binoculars import BinocularsDetector

VOCAB = 4


class FakeBatch(dict):
    """Mimics transformers.BatchEncoding (mapping + attribute access + .to)."""

    @property
    def input_ids(self):
        return self["input_ids"]

    @property
    def attention_mask(self):
        return self["attention_mask"]

    def to(self, device):
        return self


class FakeTokenizer:
    pad_token_id = 0
    pad_token = "<pad>"
    eos_token = "<eos>"

    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        self._ids = input_ids
        self._mask = attention_mask

    def __call__(self, texts, **kwargs):
        return FakeBatch(
            input_ids=self._ids[: len(texts)],
            attention_mask=self._mask[: len(texts)],
        )


def make_model(logits: torch.Tensor) -> MagicMock:
    model = MagicMock()
    model.return_value = SimpleNamespace(logits=logits)
    return model


def make_detector(obs_logits, perf_logits, input_ids, attention_mask):
    tokenizer = FakeTokenizer(input_ids, attention_mask)
    detector = BinocularsDetector.__new__(BinocularsDetector)
    detector.observer = make_model(obs_logits)
    detector.performer = make_model(perf_logits)
    detector.tokenizer = tokenizer
    detector.device = "cpu"
    detector.max_tokens = 512
    return detector


def test_identical_models_give_score_near_one():
    """When observer == performer and the distribution is uniform,
    ppl == cross_ppl, so the Binoculars score is exactly 1."""
    torch.manual_seed(0)
    seq_len = 5
    logits = torch.zeros(1, seq_len, VOCAB)  # uniform distribution
    input_ids = torch.zeros(1, seq_len, dtype=torch.long)
    mask = torch.ones(1, seq_len, dtype=torch.long)

    detector = make_detector(logits, logits.clone(), input_ids, mask)
    features = detector.score_document("irrelevant")
    assert math.isclose(features["binoculars_score"], 1.0, rel_tol=1e-5)


def test_log_rank_of_top_token_is_zero():
    """If the actual token is always the observer's argmax, rank=1, log-rank=0."""
    seq_len = 4
    obs_logits = torch.full((1, seq_len, VOCAB), -10.0)
    obs_logits[:, :, 2] = 10.0  # token 2 is always top-ranked
    input_ids = torch.full((1, seq_len), 2, dtype=torch.long)
    mask = torch.ones(1, seq_len, dtype=torch.long)

    detector = make_detector(obs_logits, obs_logits.clone(), input_ids, mask)
    features = detector.score_document("irrelevant")
    assert math.isclose(features["mean_log_rank"], 0.0, abs_tol=1e-6)


def test_confident_performer_lowers_score():
    """A performer that is confident about the actual tokens (low ppl) while the
    observer expects something else (high cross-ppl) => score << 1 (AI-like)."""
    seq_len = 6
    perf_logits = torch.full((1, seq_len, VOCAB), -10.0)
    perf_logits[:, :, 1] = 10.0  # performer is sure the answer is token 1
    obs_logits = torch.zeros(1, seq_len, VOCAB)  # observer is uniform
    input_ids = torch.ones(1, seq_len, dtype=torch.long)  # actual tokens are 1
    mask = torch.ones(1, seq_len, dtype=torch.long)

    detector = make_detector(obs_logits, perf_logits, input_ids, mask)
    features = detector.score_document("irrelevant")
    assert features["binoculars_score"] < 0.1


def test_padding_is_excluded():
    seq_len = 6
    logits = torch.zeros(2, seq_len, VOCAB)
    input_ids = torch.zeros(2, seq_len, dtype=torch.long)
    mask = torch.ones(2, seq_len, dtype=torch.long)
    mask[1, 3:] = 0  # second sequence is half padding

    detector = make_detector(logits, logits.clone(), input_ids, mask)
    results = detector.score_windows(
        [Window(text="a", sentence_indices=[0]), Window(text="b", sentence_indices=[1])]
    )
    # Uniform logits → both score 1 regardless of padding; main assert is no crash
    # and per-window results are independent.
    assert len(results) == 2
    assert math.isclose(results[1]["binoculars_score"], 1.0, rel_tol=1e-5)
