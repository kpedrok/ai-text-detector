"""FastAPI app factory. Models are loaded in the lifespan so replicas are ready-gated."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from slowapi.errors import RateLimitExceeded
from slowapi.extension import _rate_limit_exceeded_handler

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    if app.state.load_models:
        from app.ensemble import Ensemble

        logger.info("Loading detection models (profile=%s)...", settings.binoculars_profile.value)
        app.state.ensemble = Ensemble.load(settings)
        logger.info("Models loaded.")
    yield


def create_app(settings: Settings | None = None, load_models: bool | None = None) -> FastAPI:
    settings = settings or get_settings()
    if load_models is None:
        load_models = settings.load_models
    app = FastAPI(
        title="AI Text Detector",
        version="0.1.0",
        description=(
            "Estimates the probability that a text was AI-generated. "
            "Scores are probabilistic and must not be the sole basis for "
            "an academic-integrity decision."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.load_models = load_models
    app.state.ensemble = None

    from app.api.routes import limiter, router, set_rate_limit
    from app.cache import ResponseCache
    from app.inference import init_inference
    from app.middleware import BodySizeLimitMiddleware

    set_rate_limit(settings.rate_limit)
    init_inference(settings)
    app.state.cache = ResponseCache(settings)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_body_bytes)
    app.include_router(router)
    return app


app = create_app()
