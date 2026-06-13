"""Binoculars-style paired-perplexity detector (Hans et al., 2024).

Two causal LMs sharing a tokenizer: an "observer" (base) and a "performer"
(instruct). AI-generated text is unsurprising to the performer relative to
what the observer expects, so the ratio

    score = log_ppl(performer | text) / cross_ppl(observer, performer | text)

is LOWER for AI text and HIGHER for human text. The observer's logits also
give per-token log-rank (GLTR-style) for free.
"""

import logging
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from app.chunking import Window
from app.config import BINOCULARS_PAIRS, BinocularsProfile, Settings

logger = logging.getLogger(__name__)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class BinocularsFeatures:
    binoculars_score: float
    mean_log_rank: float

    def as_dict(self) -> dict[str, float]:
        return {
            "binoculars_score": self.binoculars_score,
            "mean_log_rank": self.mean_log_rank,
        }


class BinocularsDetector:
    name = "binoculars"

    def __init__(
        self,
        observer: PreTrainedModel,
        performer: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        device: str,
        max_tokens: int = 512,
    ) -> None:
        self.observer = observer
        self.performer = performer
        self.tokenizer = tokenizer
        self.device = device
        self.max_tokens = max_tokens

    @classmethod
    def load(cls, settings: Settings) -> "BinocularsDetector":
        profile = settings.binoculars_profile
        observer_id, performer_id = BINOCULARS_PAIRS[profile]
        device = resolve_device(settings.device)
        if profile == BinocularsProfile.LARGE and device == "cpu":
            raise RuntimeError(
                "The 'large' Binoculars profile (falcon-7b pair) is GPU-only; "
                "use BINOCULARS_PROFILE=small or =medium on CPU."
            )
        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        logger.info("Loading Binoculars pair %s / %s on %s", observer_id, performer_id, device)
        tokenizer = AutoTokenizer.from_pretrained(observer_id)
        observer = AutoModelForCausalLM.from_pretrained(observer_id, torch_dtype=dtype)
        performer = AutoModelForCausalLM.from_pretrained(performer_id, torch_dtype=dtype)
        observer.to(device).eval()  # type: ignore[arg-type]
        performer.to(device).eval()  # type: ignore[arg-type]
        return cls(observer, performer, tokenizer, device, settings.max_window_tokens)

    @torch.no_grad()
    def _score_batch(self, texts: list[str]) -> list[BinocularsFeatures]:
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_tokens,
        ).to(self.device)
        input_ids = encoded.input_ids
        attention_mask = encoded.attention_mask

        observer_logits = self.observer(**encoded).logits.float()
        performer_logits = self.performer(**encoded).logits.float()

        # Shift: logits at position i predict token i+1.
        shift_labels = input_ids[:, 1:]
        shift_mask = attention_mask[:, 1:].bool()
        obs_logits = observer_logits[:, :-1]
        perf_logits = performer_logits[:, :-1]

        perf_logprobs = F.log_softmax(perf_logits, dim=-1)
        obs_probs = F.softmax(obs_logits, dim=-1)

        # log_ppl(performer): mean NLL of actual tokens under the performer.
        token_nll = -perf_logprobs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)

        # cross_ppl: expected performer NLL under the observer's distribution.
        cross_nll = -(obs_probs * perf_logprobs).sum(dim=-1)

        # Observer log-rank of each actual token (GLTR-style).
        token_obs_logit = obs_logits.gather(-1, shift_labels.unsqueeze(-1))
        rank = (obs_logits > token_obs_logit).sum(dim=-1) + 1
        log_rank = torch.log(rank.float())

        results = []
        for i in range(len(texts)):
            mask = shift_mask[i]
            n = int(mask.sum().item())
            if n == 0:
                results.append(BinocularsFeatures(1.0, 0.0))
                continue
            ppl = token_nll[i][mask].mean().item()
            x_ppl = cross_nll[i][mask].mean().item()
            score = ppl / x_ppl if x_ppl > 0 else 1.0
            results.append(
                BinocularsFeatures(
                    binoculars_score=score,
                    mean_log_rank=log_rank[i][mask].mean().item(),
                )
            )
        return results

    def score_windows(self, windows: list[Window]) -> list[dict[str, float]]:
        if not windows:
            return []
        features = self._score_batch([w.text for w in windows])
        return [f.as_dict() for f in features]

    def score_document(self, text: str) -> dict[str, float]:
        return self._score_batch([text])[0].as_dict()


if __name__ == "__main__":
    # Smoke test: scores should separate directionally (human > AI).
    import sys

    logging.basicConfig(level=logging.INFO, stream=sys.stderr)

    HUMAN = (
        "Look, I'll be honest — when my grandmother first taught me to make pierogi, "
        "I burned the onions twice and tore half the dough. She didn't care. We stood "
        "in that cramped kitchen for six hours, flour everywhere, and she told me about "
        "the war, about leaving Krakow with one suitcase. The pierogi were terrible. "
        "Mine still are, a little. But every December I make them anyway, badly, "
        "because some recipes aren't really about food."
    )
    AI = (
        "The industrial revolution represents a pivotal moment in human history, "
        "fundamentally transforming the way societies organize labor and production. "
        "It is important to note that this transformation brought both significant "
        "benefits and considerable challenges. Furthermore, the rapid urbanization "
        "that accompanied industrialization led to profound social changes. In "
        "conclusion, the industrial revolution's legacy continues to shape modern "
        "economic structures and remains a topic of considerable scholarly interest."
    )

    detector = BinocularsDetector.load(Settings())
    human_score = detector.score_document(HUMAN)
    ai_score = detector.score_document(AI)
    print(f"human: {human_score}")
    print(f"ai:    {ai_score}")
    print(f"separation ok: {human_score['binoculars_score'] > ai_score['binoculars_score']}")
