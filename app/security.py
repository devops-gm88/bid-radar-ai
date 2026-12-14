"""API key authentication and per-client rate limiting.

Both concerns are optional. ``API_AUTH_KEY`` empty disables authentication, which
keeps the default local run and the offline tests unchanged. When it is set, a
request to any ``/v1/*`` route must present the key as
``Authorization: Bearer <key>`` or as ``X-API-Key: <key>``. ``/health`` stays
public for container healthchecks and ``/mcp`` keeps its own ``MCP_AUTH_TOKEN``.

Rate limiting is a sliding window: each admitted request leaves one timestamp,
and a request is refused when the window already holds
``RATE_LIMIT_PER_MINUTE`` timestamps. Redis keeps the window shared across
workers, so ``WEB_CONCURRENCY=2`` still yields one global limit per client. The
Redis path falls back to a process local window when Redis is unreachable, which
keeps a Redis outage from silently disabling the limit. A limit of 0 disables
rate limiting entirely.
"""

from __future__ import annotations

import hmac
import logging
import math
import time
import uuid
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Protocol

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 60.0
RATE_LIMIT_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]
redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
local count = redis.call('ZCARD', key)
if count < limit then
  redis.call('ZADD', key, now, member)
  redis.call('EXPIRE', key, math.ceil(window) + 1)
  return {1, count + 1, 0}
end
local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
local retry = window
if oldest[2] then
  retry = tonumber(oldest[2]) + window - now
end
if retry < 1 then
  retry = 1
end
return {0, count, math.ceil(retry)}
"""


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_s: int = 0


class RateLimiter(Protocol):
    async def check(self, client_id: str) -> RateLimitDecision:
        ...

    async def health(self) -> str:
        ...

    async def close(self) -> None:
        ...


def extract_api_key(headers: Mapping[str, str]) -> str:
    """Read the key from either accepted header, Bearer first.

    A malformed ``Authorization`` header is treated as absent so a client that
    sends both headers can still authenticate with ``X-API-Key``.
    """
    authorization = headers.get("authorization") or ""
    if authorization[:7].lower() == "bearer ":
        token = authorization[7:].strip()
        if token:
            return token
    return (headers.get("x-api-key") or "").strip()


def key_is_valid(presented: str, expected: str) -> bool:
    """Compare keys in constant time. An empty expected key never matches."""
    if not expected or not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


def client_identifier(host: str, presented_key: str) -> str:
    """Stable per-client bucket. The key fingerprint matters more than the IP."""
    if presented_key:
        return "key:" + sha256(presented_key.encode("utf-8")).hexdigest()[:16]
    return "ip:" + (host or "unknown")


class InMemoryRateLimiter:
    """Sliding window kept in process memory. Correct for one worker."""

    def __init__(self, limit: int, *, window_s: float = WINDOW_SECONDS) -> None:
        self._limit = max(1, int(limit))
        self._window_s = float(window_s)
        self._hits: dict[str, deque[float]] = {}

    async def check(self, client_id: str) -> RateLimitDecision:
        now = time.monotonic()
        cutoff = now - self._window_s
        hits = self._hits.setdefault(client_id, deque())
        while hits and hits[0] <= cutoff:
            hits.popleft()
        if len(hits) < self._limit:
            hits.append(now)
            return RateLimitDecision(
                allowed=True,
                limit=self._limit,
                remaining=self._limit - len(hits),
            )
        retry_after = math.ceil(hits[0] + self._window_s - now) if hits else 1
        return RateLimitDecision(
            allowed=False,
            limit=self._limit,
            remaining=0,
            retry_after_s=max(1, retry_after),
        )

    async def health(self) -> str:
        return "memory"

    async def close(self) -> None:
        self._hits.clear()


class RedisRateLimiter:
    """Sliding window in Redis, with a local window as the fallback.

    One Lua script does prune, count, admit and compute the retry hint in a
    single round trip, so two workers cannot both admit the same last slot.
    """

    def __init__(
        self,
        url: str,
        limit: int,
        *,
        window_s: float = WINDOW_SECONDS,
        socket_timeout_s: float = 0.5,
        retry_after_s: float = 30.0,
    ) -> None:
        self._url = url
        self._limit = max(1, int(limit))
        self._window_s = float(window_s)
        self._socket_timeout_s = socket_timeout_s
        self._resume_after_s = retry_after_s
        self._client: Any | None = None
        self._unavailable_until = 0.0
        self._warned = False
        self._fallback = InMemoryRateLimiter(self._limit, window_s=self._window_s)

    def _park(self, exc: BaseException) -> None:
        self._unavailable_until = time.monotonic() + self._resume_after_s
        if not self._warned:
            self._warned = True
            logger.warning(
                "redis rate limiter unavailable, using the local window: %s",
                type(exc).__name__,
            )

    async def _redis(self) -> Any | None:
        if time.monotonic() < self._unavailable_until:
            return None
        if self._client is not None:
            return self._client
        try:
            from redis import asyncio as redis_asyncio
        except ImportError:
            self._unavailable_until = float("inf")
            logger.warning("redis package is not installed, using the local window")
            return None
        try:
            self._client = redis_asyncio.from_url(
                self._url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=self._socket_timeout_s,
                socket_timeout=self._socket_timeout_s,
            )
        except Exception as exc:
            self._park(exc)
            return None
        return self._client

    async def check(self, client_id: str) -> RateLimitDecision:
        client = await self._redis()
        if client is None:
            return await self._fallback.check(client_id)
        now = time.time()
        member = f"{now:.6f}:{uuid.uuid4().hex}"
        try:
            allowed, count, retry_after = await client.eval(
                RATE_LIMIT_LUA,
                1,
                "bidradar:ratelimit:" + client_id,
                repr(now),
                repr(self._window_s),
                str(self._limit),
                member,
            )
        except Exception as exc:
            self._park(exc)
            return await self._fallback.check(client_id)
        if int(allowed) == 1:
            return RateLimitDecision(
                allowed=True,
                limit=self._limit,
                remaining=max(0, self._limit - int(count)),
            )
        return RateLimitDecision(
            allowed=False,
            limit=self._limit,
            remaining=0,
            retry_after_s=max(1, int(retry_after)),
        )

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


def build_rate_limiter(settings: Any) -> RateLimiter | None:
    """Return a limiter, or None when ``RATE_LIMIT_PER_MINUTE`` disables it."""
    limit = int(getattr(settings, "rate_limit_per_minute", 0) or 0)
    if limit <= 0:
        return None
    url = (getattr(settings, "redis_url", "") or "").strip()
    if not url:
        return InMemoryRateLimiter(limit)
    return RedisRateLimiter(url, limit)
