"""Authentication and rate limiting tests. Offline: fake store and scripted model."""

from __future__ import annotations

from app.security import client_identifier, key_is_valid
from conftest import FakeStore, ScriptedLLM, make_settings

SECRET = "test-api-key-not-a-real-secret"


def test_query_rejects_a_missing_key(client_factory, corpus_store):
    client = client_factory(store=corpus_store, settings=make_settings(api_auth_key=SECRET))
    response = client.post("/v1/query", json={"query": "bid bond requirement"})
    assert response.status_code == 401
    assert response.json()["detail"] == "missing or invalid API key"
    assert "Bearer" in response.headers["www-authenticate"]


def test_query_rejects_a_wrong_key(client_factory, corpus_store):
    client = client_factory(store=corpus_store, settings=make_settings(api_auth_key=SECRET))
    response = client.post(
        "/v1/query",
        json={"query": "bid bond requirement"},
        headers={"Authorization": "Bearer wrong-key"},
    )
    assert response.status_code == 401


def test_every_v1_route_requires_the_key(client_factory, store):
    client = client_factory(store=store, settings=make_settings(api_auth_key=SECRET))
    requests = [
        ("POST", "/v1/sync/bids", {"sqlite_path": "/nonexistent/bids.db"}),
        ("POST", "/v1/ingest/document", {"external_key": "k", "text": "body"}),
        ("POST", "/v1/query", {"query": "bond"}),
        ("POST", "/v1/query/stream", {"query": "bond"}),
        ("POST", "/v1/agent/qualify", {"question": "any fit?"}),
    ]
    for method, path, body in requests:
        response = client.request(method, path, json=body)
        assert response.status_code == 401, (method, path, response.text)


def test_bearer_header_authenticates(client_factory, corpus_store):
    client = client_factory(store=corpus_store, settings=make_settings(api_auth_key=SECRET))
    response = client.post(
        "/v1/query",
        json={"query": "bid bond requirement"},
        headers={"Authorization": f"Bearer {SECRET}"},
    )
    assert response.status_code == 200, response.text


def test_x_api_key_header_authenticates(client_factory, corpus_store):
    client = client_factory(store=corpus_store, settings=make_settings(api_auth_key=SECRET))
    response = client.post(
        "/v1/query",
        json={"query": "bid bond requirement"},
        headers={"X-API-Key": SECRET},
    )
    assert response.status_code == 200, response.text


def test_health_is_public(client_factory, store):
    client = client_factory(store=store, settings=make_settings(api_auth_key=SECRET))
    response = client.get("/health")
    assert response.status_code == 200


def test_rate_limit_returns_429_with_retry_after(client_factory, store):
    client = client_factory(
        store=store,
        settings=make_settings(rate_limit_per_minute=2),
    )
    body = {"query": "no candidates here"}
    assert client.post("/v1/query", json=body).status_code == 200
    assert client.post("/v1/query", json=body).status_code == 200
    limited = client.post("/v1/query", json=body)
    assert limited.status_code == 429
    retry_after = int(limited.headers["retry-after"])
    assert 1 <= retry_after <= 60
    assert limited.json()["detail"] == "rate limit exceeded"


def test_health_is_not_rate_limited(client_factory, store):
    client = client_factory(store=store, settings=make_settings(rate_limit_per_minute=1))
    for _ in range(5):
        assert client.get("/health").status_code == 200


def test_zero_limit_disables_the_limiter(client_factory, store):
    client = client_factory(store=store, settings=make_settings(rate_limit_per_minute=0))
    body = {"query": "no candidates here"}
    for _ in range(4):
        assert client.post("/v1/query", json=body).status_code == 200


def test_a_failing_key_is_not_rate_limited(client_factory, store):
    client = client_factory(
        store=store,
        settings=make_settings(api_auth_key=SECRET, rate_limit_per_minute=1),
    )
    for _ in range(4):
        response = client.post("/v1/query", json={"query": "bond"})
        assert response.status_code == 401


def test_key_comparison_rejects_empty_values():
    assert not key_is_valid("", "")
    assert not key_is_valid("anything", "")
    assert not key_is_valid("", "expected")
    assert key_is_valid("expected", "expected")


def test_client_identifier_separates_keys_and_hosts():
    assert client_identifier("10.0.0.1", "key-a") == client_identifier("10.0.0.2", "key-a")
    assert client_identifier("10.0.0.1", "key-a") != client_identifier("10.0.0.1", "key-b")
    assert client_identifier("", "") == "ip:unknown"


def test_rate_limited_request_does_not_call_the_model(client_factory, store):
    llm = ScriptedLLM()
    client = client_factory(store=store, llm=llm, settings=make_settings(rate_limit_per_minute=1))
    body = {"query": "no candidates here"}
    client.post("/v1/query", json=body)
    calls_after_first = len(llm.calls)
    assert client.post("/v1/query", json=body).status_code == 429
    assert len(llm.calls) == calls_after_first


def test_health_reports_a_cache_backend(client_factory):
    client = client_factory(store=FakeStore())
    body = client.get("/health").json()
    assert body["redis"] == "memory"
