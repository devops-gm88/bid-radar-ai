"""Query response caching.

The cache sits in front of retrieval and the language model. A hit is a stored
response, so the key must commit to everything that can change the answer: the
corpus version, the prompt version, the model id, the normalized query, the
filters and the retrieval knobs. The key is a SHA-256 over a canonical JSON
payload, which makes it deterministic across processes and safe to use as a
Redis key.

Two backends implement one protocol. ``RedisCache`` speaks to ``REDIS_URL`` and
fails open: a cache outage becomes a miss, never an error. ``InMemoryCache``
keeps the same semantics inside one process and is what the offline test suite
and a Redis-less local run use.

The corpus version is a counter, not a hash of the data. Ingestion and sync bump
it whenever they write a row, which invalidates every cached answer for the old
version at once without scanning or deleting keys. Redis expires the old keys on
their TTL.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from hashlib import sha256
from typing import Any, Protocol

logger = logging.getLogger(__name__)

CORPUS_VERSION_KEY = "bidradar:corpus_version"
CACHE_TTL_SECONDS = 3600
KEY_PREFIX = "bidradar:query:"


class CacheBackend(Protocol):
    """Key value cache with a monotonic corpus version counter."""

    async def get(self, key: str) -> str | None:
        ...

    async def set(self, key: str, value: str, ttl_s: int = CACHE_TTL_SECONDS) -> None:
        ...

    async def corpus_version(self) -> int:
        ...

    async def bump_corpus_version(self) -> int:
        ...

    async def health(self) -> str:
        ...

    async def close(self) -> None:
        ...


def normalize_query(query: str) -> str:
    """Collapse whitespace and case fold so cosmetic edits hit the same entry."""
    return " ".join((query or "").split()).casefold()


def canonical_filters(filters: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return filters with sorted keys and unset values dropped."""
    if not filters:
        return {}
    return {str(key): value for key, value in sorted(filters.items()) if value is not None}


def build_cache_key(
    *,
    corpus_version: int,
    prompt_version: str,
    model: str,
    query: str,
    filters: Mapping[str, Any] | None,
    top_k_retrieve: int,
    top_k_final: int,
    use_rerank: bool,
) -> str:
    """Deterministic cache key for one ``POST /v1/query`` request.

    Every input is placed in a dict, serialized with sorted keys and hashed. No
    Python-repr or dict-order dependence leaks into the key, so two processes
    agree and a restart does not invalidate a warm cache.
    """
    payload = {
        "corpus_version": int(corpus_version),
        "prompt_version": prompt_version,
        "model": model or "",
        "query": normalize_query(query),
        "filters": canonical_filters(filters),
        "top_k_retrieve": int(top_k_retrieve),
        "top_k_final": int(top_k_final),
        "use_rerank": bool(use_rerank),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return KEY_PREFIX + sha256(encoded.encode("utf-8")).hexdigest()


class InMemoryCache:
    """Process local cache. TTL is honored on read, the version survives bumps."""

    def __init__(self, *, prefix: str = KEY_PREFIX) -> None:
        self._prefix = prefix
        self._values: dict[str, tuple[str, float]] = {}
        self._corpus_version = 0

    async def get(self, key: str) -> str | None:
        entry = self._values.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if expires_at and expires_at <= time.monotonic():
            self._values.pop(key, None)
            return None
        return value

    async def set(self, key: str, value: str, ttl_s: int = CACHE_TTL_SECONDS) -> None:
        expires_at = time.monotonic() + ttl_s if ttl_s > 0 else 0.0
        self._values[key] = (value, expires_at)

    async def corpus_version(self) -> int:
        return self._corpus_version

    async def bump_corpus_version(self) -> int:
        self._corpus_version += 1
        return self._corpus_version

    async def health(self) -> str:
        return "memory"

    async def close(self) -> None:
        self._values.clear()


class RedisCache:
    """Redis backed cache that degrades to a miss instead of failing a request.

    After a connection error the client is parked for ``retry_after_s`` seconds
    so a dead Redis cannot add a connect timeout to every request. The next
    request after the cooldown tries again, which recovers without a restart.
    """

    def __init__(
        self,
        url: str,
        *,
        ttl_s: int = CACHE_TTL_SECONDS,
        socket_timeout_s: float = 0.5,
        retry_after_s: float = 30.0,
    ) -> None:
        self._url = url
        self._ttl_s = ttl_s
        self._socket_timeout_s = socket_timeout_s
        self._retry_after_s = retry_after_s
        self._client: Any | None = None
        self._unavailable_until = 0.0
        self._warned = False

    def _park(self, exc: BaseException) -> None:
        """Stop calling Redis for a cooldown period. The next call retries."""
        self._unavailable_until = time.monotonic() + self._retry_after_s
        if not self._warned:
            self._warned = True
            logger.warning("redis cache unavailable, serving uncached: %s", type(exc).__name__)

    def _available(self) -> bool:
        return time.monotonic() >= self._unavailable_until

    async def _redis(self) -> Any | None:
        if not self._available():
            return None
        if self._client is not None:
            return self._client
        try:
            from redis import asyncio as redis_asyncio
        except ImportError:
            self._unavailable_until = float("inf")
            logger.warning("redis package is not installed, serving uncached")
            return None
        try:
            client = redis_asyncio.from_url(
                self._url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=self._socket_timeout_s,
                socket_timeout=self._socket_timeout_s,
            )
        except Exception as exc:
            self._park(exc)
            return None
        self._client = client
        return client

    async def get(self, key: str) -> str | None:
        client = await self._redis()
        if client is None:
            return None
        try:
            return await client.get(key)
        except Exception as exc:
            self._park(exc)
            return None

    async def set(self, key: str, value: str, ttl_s: int = CACHE_TTL_SECONDS) -> None:
        client = await self._redis()
        if client is None:
            return
        try:
            await client.set(key, value, ex=int(ttl_s) if ttl_s > 0 else None)
        except Exception as exc:
            self._park(exc)

    async def corpus_version(self) -> int:
        client = await self._redis()
        if client is None:
            return 0
        try:
            value = await client.get(CORPUS_VERSION_KEY)
        except Exception as exc:
            self._park(exc)
            return 0
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    async def bump_corpus_version(self) -> int:
        client = await self._redis()
        if client is None:
            return 0
        try:
            return int(await client.incr(CORPUS_VERSION_KEY))
        except Exception as exc:
            self._park(exc)
            return 0

    async def health(self) -> str:
        client = await self._redis()
        if client is None:
            return "unavailable"
        try:
            await client.ping()
        except Exception as exc:
            self._park(exc)
            return "unavailable"
        return "ok"

    async def close(self) -> None:
        client, self._client = self._client, None
        if client is None:
            return
        try:
            await client.aclose()
        except Exception:
            pass


def build_cache(settings: Any) -> CacheBackend:
    """Redis when a URL is configured, otherwise a process local cache."""
    url = (getattr(settings, "redis_url", "") or "").strip()
    if not url:
        return InMemoryCache()
    return RedisCache(url, ttl_s=int(getattr(settings, "cache_ttl_seconds", CACHE_TTL_SECONDS)))
