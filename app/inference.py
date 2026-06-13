"""Inference offload: keep the event loop free while torch works.

Forwards run in a worker thread, gated by a semaphore — PyTorch already
parallelizes across cores, so more concurrent forwards on CPU just thrash.
"""

import anyio

from app.config import Settings
from app.ensemble import DetectionResult, Ensemble

_semaphore: anyio.Semaphore | None = None


def init_inference(settings: Settings) -> None:
    global _semaphore
    _semaphore = anyio.Semaphore(settings.inference_concurrency)


async def detect_async(
    ensemble: Ensemble, text: str, include_sentences: bool
) -> DetectionResult:
    assert _semaphore is not None, "init_inference() not called"
    async with _semaphore:
        return await anyio.to_thread.run_sync(
            ensemble.detect, text, include_sentences
        )
