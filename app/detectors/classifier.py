"""Supervised AI-text classifier.

Default checkpoint: desklib/ai-text-detector-v1.01 (DeBERTa-v3-large fine-tune,
strong on the RAID robustness benchmark). The checkpoint uses a custom
architecture — DeBERTa backbone + masked mean pooling + a single-logit head —
with no remote code on the Hub, so the class is defined here to match the
model card's reference implementation. probability = sigmoid(logit), label 1 = AI.
"""

import logging

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

from app.chunking import Window
from app.config import Settings
from app.detectors.binoculars import resolve_device

logger = logging.getLogger(__name__)


class DesklibAIDetectionModel(PreTrainedModel):
    config_class = AutoConfig  # type: ignore[assignment]
    base_model_prefix = "model"

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.init_weights()

    def forward(self, input_ids, attention_mask=None):
        outputs = self.model(input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs[0]
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        pooled = sum_embeddings / sum_mask
        return self.classifier(pooled)


class ClassifierDetector:
    name = "classifier"

    def __init__(self, model, tokenizer, device: str, max_tokens: int = 512) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_tokens = max_tokens

    @classmethod
    def load(cls, settings: Settings) -> "ClassifierDetector":
        device = resolve_device(settings.device)
        logger.info("Loading classifier %s on %s", settings.classifier_model, device)
        tokenizer = AutoTokenizer.from_pretrained(
            settings.classifier_model, revision=settings.classifier_revision
        )
        model = DesklibAIDetectionModel.from_pretrained(
            settings.classifier_model, revision=settings.classifier_revision
        )
        model.to(device).eval()
        return cls(model, tokenizer, device, settings.max_window_tokens)

    @torch.no_grad()
    def _probs(self, texts: list[str]) -> list[float]:
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_tokens,
        ).to(self.device)
        logits = self.model(
            input_ids=encoded.input_ids, attention_mask=encoded.attention_mask
        )
        return torch.sigmoid(logits.squeeze(-1).float()).cpu().tolist()

    def score_windows(self, windows: list[Window]) -> list[dict[str, float]]:
        if not windows:
            return []
        return [{"classifier_prob": p} for p in self._probs([w.text for w in windows])]

    def score_document(self, text: str) -> dict[str, float]:
        return {"classifier_prob": self._probs([text])[0]}


if __name__ == "__main__":
    # Smoke test: AI prob should exceed human prob.
    import sys

    logging.basicConfig(level=logging.INFO, stream=sys.stderr)

    from app.detectors.binoculars import __name__ as _  # noqa: F401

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

    detector = ClassifierDetector.load(Settings())
    human = detector.score_document(HUMAN)
    ai = detector.score_document(AI)
    print(f"human: {human}")
    print(f"ai:    {ai}")
    print(f"separation ok: {ai['classifier_prob'] > human['classifier_prob']}")
