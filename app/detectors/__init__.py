"""Detector protocol. Each detector turns text windows into numeric features.

Implementations are in-process for v1; the protocol keeps an RPC-client
swap possible without touching the ensemble.
"""

from typing import Protocol

from app.chunking import Window


class Detector(Protocol):
    name: str

    def score_windows(self, windows: list[Window]) -> list[dict[str, float]]:
        """Per-window feature dict (e.g. {"binoculars_score": ...})."""
        ...

    def score_document(self, text: str) -> dict[str, float]:
        """Document-level feature dict."""
        ...
