"""Read only MCP endpoint over JSON-RPC 2.0.

Only two tools are exposed: search_tenders and get_document_chunks. The
deterministic contractor fit check stays internal to the agent because it reads
profile data supplied per run and is not a general lookup.

Authentication is optional so local development stays simple. When
MCP_AUTH_TOKEN is set the request must carry an exact Bearer token, otherwise
the endpoint answers 401 before it reads the JSON-RPC body.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from .tools import ToolRunner, read_only_tool_definitions

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "bid-radar-ai", "version": "0.1.0"}

_READ_ONLY_NAMES = frozenset(
    definition["function"]["name"] for definition in read_only_tool_definitions()
)


def _rpc_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def bearer_matches(request: Request, token: str) -> bool:
    """True when the request carries the exact legacy MCP bearer token."""
    if not token:
        return False
    header = request.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer":
        return False
    return secrets.compare_digest(value.strip(), token)


def mcp_error_response(
    status_code: int,
    code: int,
    message: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=_rpc_error(None, code, message),
        headers=headers,
    )


def _authorized(request: Request, token: str) -> bool:
    if not token:
        # No token configured means local development. The service is expected
        # to bind to loopback in that mode.
        return True
    return bearer_matches(request, token)


def _tool_list() -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for definition in read_only_tool_definitions():
        function = definition["function"]
        tools.append(
            {
                "name": function["name"],
                "description": function["description"],
                "inputSchema": function["parameters"],
                "annotations": {"readOnlyHint": True},
            }
        )
    return tools


McpGuard = Callable[[Request], Awaitable[JSONResponse | None]]


async def handle_mcp_request(
    request: Request,
    runner: ToolRunner,
    auth_token: str = "",
    guard: McpGuard | None = None,
) -> Response:
    if guard is not None:
        failure = await guard(request)
        if failure is not None:
            return failure
    elif not _authorized(request, auth_token):
        return JSONResponse(
            status_code=401,
            content=_rpc_error(None, -32001, "Unauthorized"),
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(
            status_code=200, content=_rpc_error(None, -32700, "Parse error")
        )

    if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
        return JSONResponse(
            status_code=200, content=_rpc_error(None, -32600, "Invalid Request")
        )

    request_id = payload.get("id")
    method = payload.get("method")
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}

    if method == "initialize":
        result: dict[str, Any] = {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
        }
    elif method == "tools/list":
        result = {"tools": _tool_list()}
    elif method == "tools/call":
        name = str(params.get("name") or "")
        if name not in _READ_ONLY_NAMES:
            return JSONResponse(
                status_code=200,
                content=_rpc_error(request_id, -32602, f"unknown read only tool {name!r}"),
            )
        execution = await runner.execute(name, params.get("arguments") or {})
        result = {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(execution.result, default=str, ensure_ascii=False),
                }
            ],
            "isError": not execution.ok,
        }
    elif isinstance(method, str) and method.startswith("notifications/"):
        # JSON-RPC notifications have no response.
        return Response(status_code=204)
    else:
        return JSONResponse(
            status_code=200,
            content=_rpc_error(request_id, -32601, f"method not found: {method!r}"),
        )

    return JSONResponse(status_code=200, content={"jsonrpc": "2.0", "id": request_id, "result": result})


def build_mcp_router(
    runner: ToolRunner,
    auth_token: str = "",
    *,
    guard: McpGuard | None = None,
) -> APIRouter:
    router = APIRouter(tags=["mcp"])

    @router.post("/mcp")
    async def mcp_endpoint(request: Request) -> Response:
        return await handle_mcp_request(request, runner, auth_token, guard)

    return router
