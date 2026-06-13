"""API routes: /v1/detect, /v1/models, /healthz."""

from fastapi import APIRouter, Depends, HTTPException, Request
from slowapi import Limiter

from app.api.deps import get_app_settings, rate_limit_key, require_api_key
from app.cache import cache_key
from app.caveats import caveats_for
from app.config import Settings
from app.inference import detect_async
from app.language import is_english
from app.normalize import normalize_text
from app.schemas import (
    DetectRequest,
    DetectResponse,
    DocumentOut,
    ModelsResponse,
    SentenceOut,
)

limiter = Limiter(key_func=rate_limit_key)

router = APIRouter()


@router.get("/healthz")
async def healthz(request: Request) -> dict:
    return {
        "status": "ok",
        "models_loaded": request.app.state.ensemble is not None,
    }


@router.get("/v1/models", response_model=ModelsResponse)
async def models(request: Request, _key: str = Depends(require_api_key)) -> ModelsResponse:
    ensemble = _require_ensemble(request)
    return ModelsResponse(models=ensemble.model_versions())


@router.post("/v1/detect", response_model=DetectResponse)
@limiter.limit(lambda: _current_rate_limit)
async def detect(
    request: Request,
    body: DetectRequest,
    settings: Settings = Depends(get_app_settings),
    _key: str = Depends(require_api_key),
) -> DetectResponse:
    ensemble = _require_ensemble(request)

    if len(body.text) > settings.max_chars:
        raise HTTPException(
            status_code=413,
            detail=f"text exceeds {settings.max_chars} characters",
        )

    normalized = normalize_text(body.text)
    if not normalized:
        raise HTTPException(status_code=422, detail="text is empty after normalization")

    # Only gate on language when there's enough text for reliable detection.
    if len(normalized.split()) >= 20 and not is_english(normalized):
        raise HTTPException(
            status_code=422,
            detail={"error": "unsupported_language", "message": "v1 scores English text only"},
        )

    versions = ensemble.model_versions()
    key = cache_key(normalized, f"{versions['ensemble']}:{versions['calibration']}")
    cache = request.app.state.cache
    if (cached := cache.get(key)) is not None:
        return DetectResponse(**cached)

    result = await detect_async(ensemble, normalized, body.options.include_sentences)

    response = DetectResponse(
        document=DocumentOut(
            ai_probability=result.ai_probability,
            confidence_interval=result.confidence_interval,
            band=result.band,
            confidence=result.confidence,
            word_count=result.word_count,
        ),
        sentences=[SentenceOut(**vars(s)) for s in result.sentences],
        model_versions=versions,
        caveats=caveats_for(result.band, result.confidence),
    )
    cache.set(key, response.model_dump())
    return response


def _require_ensemble(request: Request):
    ensemble = request.app.state.ensemble
    if ensemble is None:
        raise HTTPException(status_code=503, detail="models not loaded")
    return ensemble


_current_rate_limit = "30/minute"


def set_rate_limit(value: str) -> None:
    global _current_rate_limit
    _current_rate_limit = value
