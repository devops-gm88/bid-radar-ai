"""Offline tests for the read only MCP endpoint."""

from __future__ import annotations

import json

from conftest import make_settings


def rpc(method: str, params: dict | None = None, request_id: int = 1) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}


def call_tool(client, name: str, arguments: dict, headers: dict | None = None):
    return client.post(
        "/mcp",
        json=rpc("tools/call", {"name": name, "arguments": arguments}),
        headers=headers or {},
    )


def test_tools_list_exposes_only_read_only_tools(client_factory, corpus_store):
    client = client_factory(store=corpus_store)
    response = client.post("/mcp", json=rpc("tools/list"))

    assert response.status_code == 200
    body = response.json()
    assert body["jsonrpc"] == "2.0"
    tools = {tool["name"]: tool for tool in body["result"]["tools"]}
    assert set(tools) == {"search_tenders", "get_document_chunks"}
    assert "check_contractor_fit" not in tools
    assert tools["search_tenders"]["inputSchema"]["required"] == ["query"]
    assert tools["search_tenders"]["description"]


def test_tools_call_search_and_fetch_chunks(client_factory, corpus_store):
    client = client_factory(store=corpus_store)

    search = call_tool(
        client,
        "search_tenders",
        {"query": "bid bond watermain halton", "open_only": False},
    )
    assert search.status_code == 200
    search_body = search.json()
    assert search_body["result"]["isError"] is False
    payload = json.loads(search_body["result"]["content"][0]["text"])
    assert payload["count"] > 0
    chunk = payload["chunks"][0]
    assert set(chunk) == {
        "chunk_id",
        "document_id",
        "bid_number",
        "title",
        "section_label",
        "excerpt",
    }

    fetched = call_tool(client, "get_document_chunks", {"document_id": chunk["document_id"]})
    assert fetched.status_code == 200
    fetched_body = fetched.json()
    assert fetched_body["result"]["isError"] is False
    document = json.loads(fetched_body["result"]["content"][0]["text"])
    assert document["document_id"] == chunk["document_id"]
    assert document["count"] > 0
    indexes = [item["chunk_index"] for item in document["chunks"]]
    assert indexes == sorted(indexes)


def test_tools_call_reports_unknown_document_without_crashing(client_factory, corpus_store):
    client = client_factory(store=corpus_store)
    response = call_tool(client, "get_document_chunks", {"document_id": "does-not-exist"})

    assert response.status_code == 200
    body = response.json()
    assert body["result"]["isError"] is True
    error = json.loads(body["result"]["content"][0]["text"])["error"]
    assert error["code"] == "document_not_found"


def test_unknown_method_returns_json_rpc_error(client_factory, corpus_store):
    client = client_factory(store=corpus_store)
    response = client.post("/mcp", json=rpc("resources/list"))
    body = response.json()
    assert body["error"]["code"] == -32601


def test_initialize_and_ping_shape(client_factory, corpus_store):
    client = client_factory(store=corpus_store)
    response = client.post("/mcp", json=rpc("initialize", {"protocolVersion": "2024-11-05"}))
    result = response.json()["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["serverInfo"]["name"] == "bid-radar-ai"
    assert "tools" in result["capabilities"]


def test_bearer_token_is_enforced_when_configured(client_factory, corpus_store):
    client = client_factory(
        store=corpus_store,
        settings=make_settings(mcp_auth_token="test-token"),
    )

    missing = client.post("/mcp", json=rpc("tools/list"))
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == -32001

    wrong = client.post(
        "/mcp", json=rpc("tools/list"), headers={"Authorization": "Bearer wrong-token"}
    )
    assert wrong.status_code == 401

    good = client.post(
        "/mcp", json=rpc("tools/list"), headers={"Authorization": "Bearer test-token"}
    )
    assert good.status_code == 200
    assert len(good.json()["result"]["tools"]) == 2
