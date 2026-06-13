"""Request dependencies: API-key auth and rate-limit key extraction."""

import secrets

from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from app.config import Settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def require_api_key(
    api_key: str | None = Security(api_key_header),
    settings: Settings = Depends(get_app_settings),
) -> str:
    """Validate X-API-Key against configured keys. Empty API_KEYS disables auth (dev only)."""
    valid_keys = settings.api_key_list
    if not valid_keys:
        return "anonymous"
    if api_key is not None:
        for key in valid_keys:
            if secrets.compare_digest(api_key, key):
                return api_key
    raise HTTPException(status_code=401, detail="invalid or missing API key")


def rate_limit_key(request: Request) -> str:
    """Rate-limit per API key when present, else per client IP."""
    api_key = request.headers.get("X-API-Key")
    if api_key:
        return api_key
    return request.client.host if request.client else "unknown"
