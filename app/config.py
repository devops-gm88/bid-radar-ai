"""Runtime configuration.

Every value has a local development default so importing the package never
requires a prepared environment. Secrets have empty defaults on purpose: the
app should fail loudly at call time rather than quietly talk to the wrong
account. ``.env`` is loaded only when it sits next to the project root.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIDS_DB = Path.home() / "Workspace" / "bid-radar" / "data" / "bids.db"
SUPPORTED_EMBEDDING_PROVIDERS = ("fastembed", "openai", "deterministic")
EMBEDDING_DIMS = 384


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Read a simple KEY=VALUE file. Blank lines and # comments are skipped."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _as_bool(value: Any, default: bool) -> bool:
    if value is None or value == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: Any, default: int) -> int:
    if value is None or value == "":
        return default
    return int(str(value).strip())


def _as_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    return float(str(value).strip())


def _parse_pricing(value: Any) -> dict[str, dict[str, float]]:
    """Parse ``LLM_PRICING_JSON`` into a price table, ignoring malformed input.

    A bad override must not stop the app from starting: the defaults in
    ``app.observability`` stay in effect and cost is still estimated.
    """
    if not value:
        return {}
    try:
        parsed = json.loads(str(value))
    except ValueError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    pricing: dict[str, dict[str, float]] = {}
    for name, rates in parsed.items():
        if not isinstance(rates, dict):
            continue
        try:
            pricing[str(name)] = {
                "input": float(rates.get("input", 0.0)),
                "output": float(rates.get("output", 0.0)),
            }
        except (TypeError, ValueError):
            continue
    return pricing


def _trace_path_from_env(env: Mapping[str, str]) -> Path | None:
    """Resolve TRACE_LOG_PATH. An explicitly empty value disables the file."""
    raw = env.get("TRACE_LOG_PATH")
    if raw is None:
        return PROJECT_ROOT / ".cache" / "traces.jsonl"
    value = raw.strip()
    return Path(value).expanduser() if value else None


@dataclass(frozen=True)
class Settings:
    postgres_dsn: str = "postgresql://bidradar:bidradar@127.0.0.1:5432/bidradar"
    postgres_connect_timeout_s: int = 5
    postgres_statement_timeout_ms: int = 15000
    postgres_pool_min_size: int = 1
    postgres_pool_max_size: int = 10
    bids_db_path: Path = DEFAULT_BIDS_DB

    # Cache. An empty REDIS_URL keeps the cache inside this process, which is
    # what offline tests and a Redis-less local run use.
    redis_url: str = ""
    cache_ttl_seconds: int = 3600

    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dims: int = EMBEDDING_DIMS
    embedding_batch_size: int = 32
    embedding_api_base_url: str = ""
    embedding_api_key: str = ""
    embedding_api_model: str = ""
    embedding_cache_dir: Path | None = None

    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_seconds: float = 60.0
    llm_max_attempts: int = 3
    llm_json_mode: bool = True

    rerank_enabled: bool = True
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    top_k_retrieve: int = 20
    top_k_final: int = 5
    rrf_k: int = 60

    chunk_size: int = 800
    chunk_overlap: int = 120

    agent_max_iterations: int = 5
    agent_max_tool_calls: int = 10
    agent_token_budget: int = 30000
    mcp_auth_token: str = ""

    # /v1/* access control. Empty API_AUTH_KEY leaves the API open, which is the
    # default for local development. A rate limit of 0 disables the limiter.
    api_auth_key: str = ""
    rate_limit_per_minute: int = 60

    # Observability. None disables the JSONL trace file, which offline tests
    # use so the suite never writes into the project cache.
    trace_log_path: Path | None = PROJECT_ROOT / ".cache" / "traces.jsonl"
    llm_pricing: dict[str, dict[str, float]] = field(default_factory=dict)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    def __post_init__(self) -> None:
        if self.embedding_dims != EMBEDDING_DIMS:
            raise ValueError(
                f"EMBEDDING_DIMS must be {EMBEDDING_DIMS} because chunks.embedding is VECTOR({EMBEDDING_DIMS})"
            )
        if self.embedding_provider not in SUPPORTED_EMBEDDING_PROVIDERS:
            raise ValueError(
                "EMBEDDING_PROVIDER must be one of " + ", ".join(SUPPORTED_EMBEDDING_PROVIDERS)
            )
        if self.chunk_overlap < 0:
            raise ValueError("CHUNK_OVERLAP must not be negative")
        if self.chunk_size < 200:
            raise ValueError("CHUNK_SIZE must be at least 200 characters")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.top_k_final > self.top_k_retrieve:
            raise ValueError("TOP_K_FINAL must not exceed TOP_K_RETRIEVE")
        if self.agent_max_iterations < 1:
            raise ValueError("AGENT_MAX_ITERATIONS must be at least 1")
        if self.agent_max_tool_calls < 1:
            raise ValueError("AGENT_MAX_TOOL_CALLS must be at least 1")
        if self.agent_token_budget < 1:
            raise ValueError("AGENT_TOKEN_BUDGET must be at least 1")
        if self.cache_ttl_seconds < 0:
            raise ValueError("CACHE_TTL_SECONDS must not be negative")
        if self.rate_limit_per_minute < 0:
            raise ValueError("RATE_LIMIT_PER_MINUTE must not be negative")
        if self.postgres_pool_min_size < 0:
            raise ValueError("POSTGRES_POOL_MIN_SIZE must not be negative")
        if self.postgres_pool_max_size < 1:
            raise ValueError("POSTGRES_POOL_MAX_SIZE must be at least 1")
        if self.postgres_pool_min_size > self.postgres_pool_max_size:
            raise ValueError("POSTGRES_POOL_MIN_SIZE must not exceed POSTGRES_POOL_MAX_SIZE")

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        dotenv_path: Path | None = None,
    ) -> Settings:
        if env is None:
            env = dict(os.environ)
            env.update(
                {
                    key: value
                    for key, value in _parse_dotenv(dotenv_path or PROJECT_ROOT / ".env").items()
                    if key not in os.environ
                }
            )
        cache_dir = env.get("EMBEDDING_CACHE_DIR") or None
        return cls(
            postgres_dsn=env.get("DATABASE_URL", cls.postgres_dsn),
            postgres_connect_timeout_s=_as_int(env.get("POSTGRES_CONNECT_TIMEOUT_S"), 5),
            postgres_statement_timeout_ms=_as_int(env.get("POSTGRES_STATEMENT_TIMEOUT_MS"), 15000),
            postgres_pool_min_size=_as_int(env.get("POSTGRES_POOL_MIN_SIZE"), 1),
            postgres_pool_max_size=_as_int(env.get("POSTGRES_POOL_MAX_SIZE"), 10),
            bids_db_path=Path(env.get("BIDS_DB_PATH", str(DEFAULT_BIDS_DB))).expanduser(),
            redis_url=(env.get("REDIS_URL") or "").strip(),
            cache_ttl_seconds=_as_int(env.get("CACHE_TTL_SECONDS"), 3600),
            embedding_provider=env.get("EMBEDDING_PROVIDER", "fastembed"),
            embedding_model=env.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            embedding_dims=_as_int(env.get("EMBEDDING_DIMS"), EMBEDDING_DIMS),
            embedding_batch_size=_as_int(env.get("EMBEDDING_BATCH_SIZE"), 32),
            embedding_api_base_url=env.get("EMBEDDING_API_BASE_URL", ""),
            embedding_api_key=env.get("EMBEDDING_API_KEY", ""),
            embedding_api_model=env.get("EMBEDDING_API_MODEL", ""),
            embedding_cache_dir=Path(cache_dir).expanduser() if cache_dir else None,
            llm_base_url=env.get("LLM_BASE_URL", ""),
            llm_api_key=env.get("LLM_API_KEY", ""),
            llm_model=env.get("LLM_MODEL", ""),
            llm_timeout_seconds=_as_float(env.get("LLM_TIMEOUT_SECONDS"), 60.0),
            llm_max_attempts=_as_int(env.get("LLM_MAX_ATTEMPTS"), 3),
            llm_json_mode=_as_bool(env.get("LLM_JSON_MODE"), True),
            rerank_enabled=_as_bool(env.get("RERANK_ENABLED"), True),
            rerank_model=env.get("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"),
            top_k_retrieve=_as_int(env.get("TOP_K_RETRIEVE"), 20),
            top_k_final=_as_int(env.get("TOP_K_FINAL"), 5),
            rrf_k=_as_int(env.get("RRF_K"), 60),
            chunk_size=_as_int(env.get("CHUNK_SIZE"), 800),
            chunk_overlap=_as_int(env.get("CHUNK_OVERLAP"), 120),
            agent_max_iterations=_as_int(env.get("AGENT_MAX_ITERATIONS"), 5),
            agent_max_tool_calls=_as_int(env.get("AGENT_MAX_TOOL_CALLS"), 10),
            agent_token_budget=_as_int(env.get("AGENT_TOKEN_BUDGET"), 30000),
            mcp_auth_token=env.get("MCP_AUTH_TOKEN", ""),
            api_auth_key=(env.get("API_AUTH_KEY") or "").strip(),
            rate_limit_per_minute=_as_int(env.get("RATE_LIMIT_PER_MINUTE"), 60),
            trace_log_path=_trace_path_from_env(env),
            llm_pricing=_parse_pricing(env.get("LLM_PRICING_JSON")),
            langfuse_public_key=env.get("LANGFUSE_PUBLIC_KEY", ""),
            langfuse_secret_key=env.get("LANGFUSE_SECRET_KEY", ""),
            langfuse_host=env.get("LANGFUSE_HOST", ""),
        )

    def redacted_dsn(self) -> str:
        """Return the DSN with the password replaced, for logs and health output."""
        if "://" not in self.postgres_dsn:
            return "postgresql://?"
        scheme, _, rest = self.postgres_dsn.partition("://")
        if "@" not in rest:
            return f"{scheme}://{rest}"
        credentials, _, host = rest.rpartition("@")
        user, _, _password = credentials.partition(":")
        return f"{scheme}://{user}:***@{host}"
