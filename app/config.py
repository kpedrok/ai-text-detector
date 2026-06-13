"""Application settings, loaded from environment variables / .env."""

from enum import Enum
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class BinocularsProfile(str, Enum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


# Observer (base) / performer (instruct) pairs. Must share a tokenizer.
BINOCULARS_PAIRS: dict[BinocularsProfile, tuple[str, str]] = {
    BinocularsProfile.SMALL: (
        "HuggingFaceTB/SmolLM2-360M",
        "HuggingFaceTB/SmolLM2-360M-Instruct",
    ),
    BinocularsProfile.MEDIUM: (
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-1.5B-Instruct",
    ),
    BinocularsProfile.LARGE: (
        "tiiuae/falcon-7b",
        "tiiuae/falcon-7b-instruct",
    ),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Auth: comma-separated static API keys. Empty string disables auth (dev only).
    api_keys: str = ""

    # Set false to boot the API without loading model weights (scaffold/dev).
    load_models: bool = True

    # Detection models
    binoculars_profile: BinocularsProfile = BinocularsProfile.SMALL
    classifier_model: str = "desklib/ai-text-detector-v1.01"
    classifier_revision: str | None = "5fdea974cd4287c61674951ec78803aa274e2fb7"
    device: str = "auto"  # auto | cpu | cuda | mps

    # Calibration artifact
    calibration_path: str = "app/artifacts/calibration_v1.json"

    # Limits
    rate_limit: str = "30/minute"
    max_body_bytes: int = 256 * 1024
    max_chars: int = 50_000
    min_words: int = 50
    low_confidence_words: int = 150

    # Inference
    inference_concurrency: int = 2
    max_window_tokens: int = 512

    # Cache
    cache_size: int = 2048
    redis_url: str | None = None

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
