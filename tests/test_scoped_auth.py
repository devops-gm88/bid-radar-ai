"""Scoped tenant auth, JWT, scope, and per-tenant rate limit tests."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import time

from app.config import Settings, parse_auth_keys_json
from app.security import RedisRateLimiter, tenant_identifier
from conftest import make_settings

JWT_SECRET = "test-jwt-secret-not-a-real-secret"
QUERY_BODY = {"query": "no candidates here"}


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _jwt(claims: dict, secret: str = JWT_SECRET) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    first = _b64url(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    second = _b64url(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{first}.{second}".encode("ascii")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{first}.{second}.{_b64url(signature)}"


def _keys(payload: dict) -> dict:
    return parse_auth_keys_json(json.dumps(payload))


def _claims(**overrides) -> dict:
    claims = {
        "sub": "user-1",
        "tenant_id": "tenant-jwt",
        "tier": "pro",
        "scopes": ["query"],
        "exp": int(time.time()) + 600,
    }
    claims.update(overrides)
    return claims


def test_scoped_key_maps_tenant_and_allows_query(client_factory, corpus_store):
    keys = _keys({"pro-key-a": {"tenant_id": "acme", "tier": "pro", "scopes": ["query"]}})
    client = client_factory(
        store=corpus_store,
        settings=make_settings(api_auth_keys=keys),
    )
    response = client.post(
        "/v1/query",
        json={"query": "bid bond requirement"},
        headers={"X-API-Key": "pro-key-a"},
    )
    assert response.status_code == 200, response.text


def test_scoped_key_rejects_an_unknown_key(client_factory, store):
    keys = _keys({"pro-key-a": {"tenant_id": "acme", "tier": "pro", "scopes": ["query"]}})
    client = client_factory(store=store, settings=make_settings(api_auth_keys=keys))
    response = client.post(
        "/v1/query",
        json=QUERY_BODY,
        headers={"Authorization": "Bearer wrong-key"},
    )
    assert response.status_code == 401


def test_scoped_key_missing_scope_returns_403(client_factory, store):
    keys = _keys({"mcp-only": {"tenant_id": "acme", "tier": "pro", "scopes": ["mcp"]}})
    client = client_factory(store=store, settings=make_settings(api_auth_keys=keys))
    response = client.post(
        "/v1/query",
        json=QUERY_BODY,
        headers={"X-API-Key": "mcp-only"},
    )
    assert response.status_code == 403
    assert response.json()["detail"] == "missing required scope: query"
    assert "insufficient_scope" in response.headers["www-authenticate"]


def test_mcp_enforces_scope_when_api_auth_is_enabled(client_factory, store):
    query_keys = _keys({"query-only": {"tenant_id": "acme", "scopes": ["query"]}})
    query_client = client_factory(
        store=store,
        settings=make_settings(api_auth_keys=query_keys),
    )
    denied = query_client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={"X-API-Key": "query-only"},
    )
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == -32003

    mcp_keys = _keys({"mcp-only": {"tenant_id": "acme", "scopes": ["mcp"]}})
    mcp_client = client_factory(
        store=store,
        settings=make_settings(api_auth_keys=mcp_keys),
    )
    allowed = mcp_client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={"X-API-Key": "mcp-only"},
    )
    assert allowed.status_code == 200


def test_rate_limit_windows_are_isolated_per_tenant(client_factory, store):
    keys = _keys(
        {
            "key-a": {"tenant_id": "tenant-a", "tier": "pro", "scopes": ["query"]},
            "key-b": {"tenant_id": "tenant-b", "tier": "pro", "scopes": ["query"]},
        }
    )
    client = client_factory(
        store=store,
        settings=make_settings(api_auth_keys=keys, rate_limit_per_minute=1),
    )
    headers_a = {"X-API-Key": "key-a"}
    headers_b = {"X-API-Key": "key-b"}
    assert client.post("/v1/query", json=QUERY_BODY, headers=headers_a).status_code == 200
    assert client.post("/v1/query", json=QUERY_BODY, headers=headers_b).status_code == 200
    assert client.post("/v1/query", json=QUERY_BODY, headers=headers_a).status_code == 429
    assert client.post("/v1/query", json=QUERY_BODY, headers=headers_b).status_code == 429


def test_valid_hs256_jwt_authenticates(client_factory, corpus_store):
    client = client_factory(
        store=corpus_store,
        settings=make_settings(supabase_jwt_secret=JWT_SECRET),
    )
    response = client.post(
        "/v1/query",
        json={"query": "bid bond requirement"},
        headers={"Authorization": f"Bearer {_jwt(_claims())}"},
    )
    assert response.status_code == 200, response.text


def test_invalid_and_expired_jwts_are_rejected(client_factory, store):
    client = client_factory(
        store=store,
        settings=make_settings(supabase_jwt_secret=JWT_SECRET),
    )
    wrong_signature = client.post(
        "/v1/query",
        json=QUERY_BODY,
        headers={"Authorization": "Bearer " + _jwt(_claims(), secret="wrong-secret")},
    )
    expired = client.post(
        "/v1/query",
        json=QUERY_BODY,
        headers={
            "Authorization": "Bearer " + _jwt(_claims(exp=int(time.time()) - 3600))
        },
    )
    malformed = client.post(
        "/v1/query",
        json=QUERY_BODY,
        headers={"Authorization": "Bearer not.a.jwt"},
    )
    assert wrong_signature.status_code == 401
    assert expired.status_code == 401
    assert malformed.status_code == 401


def test_jwt_missing_scope_returns_403(client_factory, store):
    client = client_factory(
        store=store,
        settings=make_settings(supabase_jwt_secret=JWT_SECRET),
    )
    response = client.post(
        "/v1/query",
        json=QUERY_BODY,
        headers={"Authorization": "Bearer " + _jwt(_claims(scopes=["ingest"]))},
    )
    assert response.status_code == 403
    assert response.json()["detail"] == "missing required scope: query"


def test_jwt_with_mcp_scope_opens_mcp(client_factory, store):
    client = client_factory(
        store=store,
        settings=make_settings(supabase_jwt_secret=JWT_SECRET),
    )
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={"Authorization": "Bearer " + _jwt(_claims(scopes=["mcp"]))},
    )
    assert response.status_code == 200


def test_settings_parse_scoped_keys_and_reject_a_broken_map():
    settings = Settings.from_env(
        {
            "API_AUTH_KEYS_JSON": json.dumps(
                {
                    "tenant-key": {
                        "tenant_id": "tenant-a",
                        "tier": "pro",
                        "scopes": ["query", "mcp"],
                    }
                }
            ),
            "SUPABASE_JWT_SECRET": JWT_SECRET,
        }
    )
    assert settings.api_auth_enabled
    assert settings.api_auth_keys["tenant-key"]["tenant_id"] == "tenant-a"
    assert settings.api_auth_keys["tenant-key"]["scopes"] == ("query", "mcp")

    try:
        Settings.from_env({"API_AUTH_KEYS_JSON": "not-json"})
    except ValueError as exc:
        assert "API_AUTH_KEYS_JSON" in str(exc)
    else:
        raise AssertionError("a malformed auth key map must fail closed")


class _FailingRedis:
    async def eval(self, *args, **kwargs):
        raise ConnectionError("redis unavailable")

    async def ping(self):
        raise ConnectionError("redis unavailable")

    async def aclose(self):
        return None


def test_redis_outage_falls_back_to_per_tenant_memory_windows(client_factory, store):
    limiter = RedisRateLimiter("redis://127.0.0.1:1/0", 1)
    limiter._client = _FailingRedis()
    keys = _keys(
        {
            "key-a": {"tenant_id": "tenant-a", "scopes": ["query"]},
            "key-b": {"tenant_id": "tenant-b", "scopes": ["query"]},
        }
    )
    client = client_factory(
        store=store,
        settings=make_settings(api_auth_keys=keys),
        rate_limiter=limiter,
    )
    headers_a = {"X-API-Key": "key-a"}
    headers_b = {"X-API-Key": "key-b"}
    assert client.post("/v1/query", json=QUERY_BODY, headers=headers_a).status_code == 200
    assert client.post("/v1/query", json=QUERY_BODY, headers=headers_b).status_code == 200
    assert client.post("/v1/query", json=QUERY_BODY, headers=headers_a).status_code == 429
    assert client.post("/v1/query", json=QUERY_BODY, headers=headers_b).status_code == 429
    assert asyncio.run(limiter.health()) == "unavailable"
    assert tenant_identifier("tenant-a") == "tenant:tenant-a"
