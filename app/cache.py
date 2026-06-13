"""Response cache: sha256(normalized text + ensemble/calibration version) -> response.

In-process LRU by default; Redis (shared across replicas) when REDIS_URL is set.
"""

import hashlib
import json
import logging

from cachetools import LRUCache

from app.config import Settings

logger = logging.getLogger(__name__)


def cache_key(text: str, version: str) -> str:
    return hashlib.sha256(f"{version}\x00{text}".encode()).hexdigest()


class ResponseCache:
    def __init__(self, settings: Settings):
        self._lru: LRUCache = LRUCache(maxsize=settings.cache_size)
        self._redis = None
        if settings.redis_url:
            import redis

            self._redis = redis.Redis.from_url(settings.redis_url, decode_responses=True)
            logger.info("Response cache backed by Redis at %s", settings.redis_url)

    def get(self, key: str) -> dict | None:
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:  # Redis down -> degrade to LRU, never fail a request
                logger.warning("Redis get failed; falling back to in-process cache")
        return self._lru.get(key)

    def set(self, key: str, value: dict) -> None:
        self._lru[key] = value
        if self._redis is not None:
            try:
                self._redis.set(key, json.dumps(value), ex=86400)
            except Exception:
                logger.warning("Redis set failed; entry kept in in-process cache only")
