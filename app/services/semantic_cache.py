import asyncio
import logging
import os
from dataclasses import dataclass
from threading import Lock
from typing import Any

try:
    from redisvl.extensions.cache.llm import SemanticCache  # type: ignore[import-not-found]
    from redisvl.utils.vectorize import HFTextVectorizer  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency guard
    SemanticCache = None
    HFTextVectorizer = None

logger = logging.getLogger(__name__)

DEFAULT_EMBED_MODEL = "redis/langcache-embed-v1"
DEFAULT_DISTANCE_THRESHOLD = 0.1


@dataclass
class SemanticCacheHit:
    response: str
    distance: float


class SemanticCacheService:
    def __init__(self) -> None:
        enabled_value = os.getenv("SEMANTIC_CACHE_ENABLED", "true").strip().lower()
        self.enabled = enabled_value not in {"0", "false", "no"}

        self.redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        self.cache_name = os.getenv("SEMANTIC_CACHE_NAME", "meridian_semantic_cache")
        self.embed_model = os.getenv("SEMANTIC_CACHE_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self.distance_threshold = float(
            os.getenv("SEMANTIC_CACHE_DISTANCE_THRESHOLD", str(DEFAULT_DISTANCE_THRESHOLD))
        )

        self._semantic_cache = None

        if not self.enabled:
            logger.info("Semantic cache is disabled by configuration")
            return

        if SemanticCache is None or HFTextVectorizer is None:
            logger.warning(
                "Semantic cache dependencies unavailable. Install redisvl to enable it."
            )
            self.enabled = False
            return

        try:
            vectorizer = HFTextVectorizer(self.embed_model)
            self._semantic_cache = SemanticCache(
                name=self.cache_name,
                redis_url=self.redis_url,
                distance_threshold=self.distance_threshold,
                vectorizer=vectorizer,
            )
            logger.info(
                "Semantic cache initialised | model=%s threshold=%s",
                self.embed_model,
                self.distance_threshold,
            )
        except Exception as exc:
            logger.exception("Failed to initialise semantic cache: %s", exc)
            self.enabled = False

    def lookup(self, prompt: str, user_id: int, model_name: str) -> SemanticCacheHit | None:
        if not self.enabled or not self._semantic_cache:
            return None

        try:
            rows = self._semantic_cache.check(
                prompt=prompt,
                return_fields=["response", "prompt_distance", "metadata"],
                num_results=1,
            )
        except Exception as exc:
            logger.exception("Semantic cache lookup failed: %s", exc)
            return None

        if not rows:
            return None

        row = rows[0]
        cached_response = row.get("response")
        if not cached_response:
            return None

        # RedisVL stores distance as prompt_distance; fall back to threshold if missing
        distance = float(row.get("prompt_distance", self.distance_threshold))

        # Enforce per-tenant isolation: skip hits from a different user or model
        stored_metadata = row.get("metadata") or {}
        if str(stored_metadata.get("user_id", user_id)) != str(user_id):
            return None
        if stored_metadata.get("model_name", model_name) != model_name:
            return None

        logger.info(
            "Semantic cache hit | user=%s model=%s distance=%.4f",
            user_id, model_name, distance,
        )
        return SemanticCacheHit(response=str(cached_response), distance=distance)

    def store(
        self,
        prompt: str,
        response: str,
        user_id: int,
        model_name: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled or not self._semantic_cache:
            return

        merged_metadata: dict[str, Any] = {
            "user_id": str(user_id),
            "model_name": model_name,
        }
        if metadata:
            merged_metadata.update(metadata)

        try:
            self._semantic_cache.store(
                prompt=prompt,
                response=response,
                metadata=merged_metadata,
            )
            logger.info(
                "Semantic cache stored | user=%s model=%s",
                user_id, model_name,
            )
        except Exception as exc:
            logger.exception("Semantic cache store failed: %s", exc)

    async def lookup_async(self, prompt: str, user_id: int, model_name: str) -> SemanticCacheHit | None:
        return await asyncio.to_thread(self.lookup, prompt, user_id, model_name)

    async def store_async(
        self,
        prompt: str,
        response: str,
        user_id: int,
        model_name: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        await asyncio.to_thread(self.store, prompt, response, user_id, model_name, metadata)


_semantic_cache_service: SemanticCacheService | None = None
_semantic_cache_lock = Lock()


def get_semantic_cache_service() -> SemanticCacheService:
    global _semantic_cache_service
    if _semantic_cache_service is None:
        with _semantic_cache_lock:
            if _semantic_cache_service is None:
                _semantic_cache_service = SemanticCacheService()
    return _semantic_cache_service