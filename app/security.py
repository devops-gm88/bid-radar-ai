"""Scoped authentication and per-tenant rate limiting.

All auth sources are optional. When every source is empty the API stays open,
which keeps local development and the offline tests unchanged. A request can
present a scoped key from ``API_AUTH_KEYS_JSON``, the legacy single
``API_AUTH_KEY``, or a Supabase JWT verified by ``SUPABASE_JWT_SECRET`` (HS256)
or ``SUPABASE_JWT_JWKS_URL``. ``/health`` stays public. The legacy MCP bearer
token remains valid alongside the new API credentials.

Rate limiting is a sliding window keyed by the authenticated tenant id. Each
admitted request leaves one timestamp, and a request is refused when the window
already holds ``RATE_LIMIT_PER_MINUTE`` timestamps. Redis keeps the window
shared across workers. The Redis path falls back to a process local window when
Redis is unreachable, so an outage does not disable the limit. A limit of 0
disables rate limiting entirely.
"""

from __future__ import annotations

import base64
import hmac
import json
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


SCOPE_QUERY = "query"
SCOPE_MCP = "mcp"
SCOPE_INGEST = "ingest"
SCOPE_AGENT = "agent"
ALL_SCOPES = frozenset({SCOPE_QUERY, SCOPE_MCP, SCOPE_INGEST, SCOPE_AGENT})
DEFAULT_SCOPES = frozenset({SCOPE_QUERY})


@dataclass(frozen=True)
class AuthPrincipal:
    """One authenticated caller. Tenant identity drives rate limiting."""

    tenant_id: str
    tier: str = "default"
    scopes: frozenset[str] = frozenset()
    key_id: str = ""
    method: str = "scoped_key"

    def has_scope(self, scope: str) -> bool:
        return "*" in self.scopes or scope in self.scopes


def tenant_identifier(tenant_id: str) -> str:
    """Stable rate limit bucket for an authenticated tenant."""
    return "tenant:" + (tenant_id or "unknown")


def _b64url_decode(value: str) -> bytes | None:
    padding = "=" * (-len(value) % 4)
    try:
        return base64.urlsafe_b64decode(value + padding)
    except Exception:
        return None


def _decode_json_segment(value: str) -> dict[str, Any] | None:
    raw = _b64url_decode(value)
    if raw is None:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _normalize_claim_scopes(value: Any) -> frozenset[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts = value.replace(",", " ").split()
    elif isinstance(value, (list, tuple, set)):
        parts = [str(item) for item in value]
    else:
        return None
    scopes = frozenset(part.strip().lower() for part in parts if part.strip())
    return scopes or None


def _principal_from_claims(
    claims: Mapping[str, Any], *, key_id: str, method: str
) -> AuthPrincipal | None:
    app_metadata = claims.get("app_metadata")
    user_metadata = claims.get("user_metadata")
    if not isinstance(app_metadata, Mapping):
        app_metadata = {}
    if not isinstance(user_metadata, Mapping):
        user_metadata = {}

    tenant_id = (
        claims.get("tenant_id")
        or claims.get("org_id")
        or app_metadata.get("tenant_id")
        or app_metadata.get("org_id")
        or user_metadata.get("tenant_id")
        or claims.get("sub")
    )
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        return None

    tier = (
        claims.get("tier")
        or claims.get("plan")
        or app_metadata.get("tier")
        or app_metadata.get("plan")
        or "default"
    )
    if not isinstance(tier, str) or not tier.strip():
        tier = "default"

    scopes: frozenset[str] | None = None
    for container in (claims, app_metadata, user_metadata):
        for field_name in ("scopes", "api_scopes", "scope"):
            if field_name not in container:
                continue
            scopes = _normalize_claim_scopes(container.get(field_name))
            if scopes is not None:
                break
        if scopes is not None:
            break
    if scopes is None:
        scopes = DEFAULT_SCOPES

    return AuthPrincipal(
        tenant_id=tenant_id.strip(),
        tier=tier.strip(),
        scopes=scopes,
        key_id=key_id,
        method=method,
    )


class JwtVerifier:
    """Verify Supabase style JWTs with HS256 or a remote JWKS endpoint."""

    def __init__(
        self,
        *,
        secret: str = "",
        jwks_url: str = "",
        audience: str = "",
        issuer: str = "",
        algorithms: tuple[str, ...] = ("HS256", "RS256", "ES256"),
        leeway_s: float = 30.0,
    ) -> None:
        self._secret = secret.strip()
        self._jwks_url = jwks_url.strip()
        self._audience = audience.strip()
        self._issuer = issuer.strip()
        self._algorithms = tuple(algorithm.upper() for algorithm in algorithms)
        self._leeway_s = float(leeway_s)
        self._jwt: Any | None = None
        self._jwks_client: Any | None = None
        if self._jwks_url:
            try:
                import jwt
            except ImportError:
                logger.warning(
                    "PyJWT is not installed, JWKS verification is unavailable"
                )
            else:
                self._jwt = jwt
                try:
                    self._jwks_client = jwt.PyJWKClient(self._jwks_url, cache_keys=True)
                except Exception as exc:
                    logger.warning(
                        "could not configure the JWKS client: %s",
                        type(exc).__name__,
                    )

    @property
    def configured(self) -> bool:
        return bool(self._secret or self._jwks_url)

    def _claims_valid(self, claims: Mapping[str, Any]) -> bool:
        now = time.time()
        expires = claims.get("exp")
        if isinstance(expires, bool) or not isinstance(expires, (int, float)):
            return False
        if now > float(expires) + self._leeway_s:
            return False
        not_before = claims.get("nbf")
        if not_before is not None:
            if isinstance(not_before, bool) or not isinstance(not_before, (int, float)):
                return False
            if now < float(not_before) - self._leeway_s:
                return False
        if self._issuer and str(claims.get("iss") or "") != self._issuer:
            return False
        if self._audience:
            audience = claims.get("aud")
            audiences = audience if isinstance(audience, list) else [audience]
            if self._audience not in {str(item) for item in audiences}:
                return False
        return True

    def verify(self, token: str) -> AuthPrincipal | None:
        if not token or token.count(".") != 2:
            return None
        header_segment, payload_segment, signature_segment = token.split(".")
        header = _decode_json_segment(header_segment)
        claims = _decode_json_segment(payload_segment)
        if header is None or claims is None:
            return None
        algorithm = str(header.get("alg") or "").upper()
        try:
            signing_input = f"{header_segment}.{payload_segment}".encode("ascii")
        except UnicodeEncodeError:
            return None

        if algorithm == "HS256":
            if not self._secret or "HS256" not in self._algorithms:
                return None
            expected = hmac.new(
                self._secret.encode("utf-8"), signing_input, "sha256"
            ).digest()
            presented = _b64url_decode(signature_segment)
            if presented is None or not hmac.compare_digest(expected, presented):
                return None
        elif algorithm in self._algorithms and self._jwks_client is not None:
            if self._jwt is None:
                return None
            try:
                signing_key = self._jwks_client.get_signing_key_from_jwt(token)
                claims = self._jwt.decode(
                    token,
                    signing_key.key,
                    algorithms=[algorithm],
                    audience=self._audience or None,
                    issuer=self._issuer or None,
                    options={"verify_aud": bool(self._audience)},
                )
            except Exception:
                return None
        else:
            return None

        if not isinstance(claims, Mapping) or not self._claims_valid(claims):
            return None
        key_id = "jwt:" + sha256(token.encode("utf-8")).hexdigest()[:16]
        return _principal_from_claims(claims, key_id=key_id, method="supabase_jwt")


class ApiAuthenticator:
    """Resolve a presented credential into a tenant and scope set."""

    def __init__(
        self,
        *,
        single_key: str = "",
        scoped_keys: Mapping[str, Mapping[str, Any]] | None = None,
        jwt_secret: str = "",
        jwks_url: str = "",
        jwt_audience: str = "",
        jwt_issuer: str = "",
        jwt_algorithms: tuple[str, ...] = ("HS256", "RS256", "ES256"),
    ) -> None:
        self._single_key = single_key.strip()
        self._scoped_keys = tuple((scoped_keys or {}).values())
        self._jwt = JwtVerifier(
            secret=jwt_secret,
            jwks_url=jwks_url,
            audience=jwt_audience,
            issuer=jwt_issuer,
            algorithms=jwt_algorithms,
        )
        self._enabled = bool(
            self._single_key or self._scoped_keys or self._jwt.configured
        )

    @classmethod
    def from_settings(cls, settings: Any) -> ApiAuthenticator:
        return cls(
            single_key=getattr(settings, "api_auth_key", ""),
            scoped_keys=getattr(settings, "api_auth_keys", {}),
            jwt_secret=getattr(settings, "supabase_jwt_secret", ""),
            jwks_url=getattr(settings, "supabase_jwt_jwks_url", ""),
            jwt_audience=getattr(settings, "supabase_jwt_audience", ""),
            jwt_issuer=getattr(settings, "supabase_jwt_issuer", ""),
            jwt_algorithms=getattr(
                settings, "supabase_jwt_algorithms", ("HS256", "RS256", "ES256")
            ),
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

    def authenticate(self, presented: str) -> AuthPrincipal | None:
        if not presented:
            return None
        matched: Mapping[str, Any] | None = None
        for entry in self._scoped_keys:
            if key_is_valid(presented, str(entry.get("key", ""))):
                matched = entry
        if matched is not None:
            raw_scopes = matched.get("scopes")
            if raw_scopes is None:
                scopes = DEFAULT_SCOPES
            elif isinstance(raw_scopes, str):
                scopes = frozenset(
                    part.strip().lower()
                    for part in raw_scopes.replace(",", " ").split()
                    if part.strip()
                )
            else:
                scopes = frozenset(
                    str(scope).strip().lower()
                    for scope in raw_scopes
                    if str(scope).strip()
                )
            if "*" in scopes:
                scopes = frozenset({"*"})
            return AuthPrincipal(
                tenant_id=str(matched.get("tenant_id") or "default"),
                tier=str(matched.get("tier") or "default"),
                scopes=scopes,
                key_id=str(matched.get("key_id") or ""),
                method="scoped_key",
            )
        if self._single_key and key_is_valid(presented, self._single_key):
            return AuthPrincipal(
                tenant_id="default",
                tier="default",
                scopes=ALL_SCOPES,
                key_id="single",
                method="single_api_key",
            )
        if self._jwt.configured:
            return self._jwt.verify(presented)
        return None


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
