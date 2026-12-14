"""Embedding providers behind one small protocol.

Two real providers ship in milestone 1:

* ``FastEmbedEmbedder`` runs ``BAAI/bge-small-en-v1.5`` locally through
  fastembed. It needs no API key and downloads model weights on first use.
* ``OpenAICompatEmbedder`` talks to any OpenAI compatible embeddings endpoint
  (OpenAI, Together, a local gateway) and is selected with
  ``EMBEDDING_PROVIDER=openai``.

``DeterministicHashEmbedder`` is a dependency free bag of hashed tokens with the
same 384 dimensions. It exists for offline tests and for smoke runs where a
model download is not acceptable. It is not a semantic model and must never be
used for production ranking.

All providers are synchronous because fastembed is synchronous. Async callers
run them in a worker thread with ``asyncio.to_thread``.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from .config import EMBEDDING_DIMS, Settings

_TOKEN = re.compile(r"[a-z0-9]+")


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider cannot produce vectors."""


@runtime_checkable
class Embedder(Protocol):
    """Minimal surface used by ingestion and retrieval."""

    dims: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


def _check_dimensions(vector: Sequence[float], dims: int, provider: str) -> list[float]:
    values = [float(value) for value in vector]
    if len(values) != dims:
        raise EmbeddingError(
            f"{provider} returned {len(values)} dimensions but the schema expects {dims}"
        )
    return values


@dataclass
class FastEmbedEmbedder:
    """Local fastembed embeddings, no API key required."""

    model_name: str = "BAAI/bge-small-en-v1.5"
    dims: int = EMBEDDING_DIMS
    batch_size: int = 32
    cache_dir: Path | None = None

    def __post_init__(self) -> None:
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise EmbeddingError(
                    "fastembed is not installed. Run pip install fastembed or set EMBEDDING_PROVIDER=openai"
                ) from exc
            kwargs = {"model_name": self.model_name}
            if self.cache_dir is not None:
                kwargs["cache_dir"] = str(self.cache_dir)
            self._model = TextEmbedding(**kwargs)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        texts = list(texts)
        if not texts:
            return []
        model = self._load()
        try:
            raw = list(model.embed(texts, batch_size=self.batch_size))
        except Exception as exc:  # fastembed raises bare exceptions for download and ONNX faults
            raise EmbeddingError(f"fastembed failed: {exc}") from exc
        return [
            _check_dimensions(vector, self.dims, "fastembed") for vector in raw
        ]

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_documents([text])
        return vectors[0] if vectors else [0.0] * self.dims


@dataclass
class OpenAICompatEmbedder:
    """Embeddings from any OpenAI compatible endpoint."""

    api_base_url: str = ""
    api_key: str = ""
    model: str = ""
    dims: int = EMBEDDING_DIMS
    batch_size: int = 32

    def __post_init__(self) -> None:
        self._client = None

    def _load(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise EmbeddingError("openai is not installed. Run pip install openai") from exc
            if not self.api_key:
                raise EmbeddingError("EMBEDDING_API_KEY is not set for the openai embedding provider")
            self._client = OpenAI(
                base_url=self.api_base_url or None,
                api_key=self.api_key,
                timeout=60.0,
            )
        return self._client

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        texts = list(texts)
        if not texts:
            return []
        if not self.model:
            raise EmbeddingError("EMBEDDING_API_MODEL is not set for the openai embedding provider")
        client = self._load()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            try:
                response = client.embeddings.create(model=self.model, input=batch)
            except Exception as exc:
                raise EmbeddingError(f"embedding request failed: {exc}") from exc
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(
                _check_dimensions(item.embedding, self.dims, "embeddings endpoint") for item in ordered
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_documents([text])
        return vectors[0] if vectors else [0.0] * self.dims


@dataclass
class DeterministicHashEmbedder:
    """Test only embedder. Hashed token counts, L2 normalized, 384 dims.

    Two runs always produce identical vectors, so retrieval and ingestion tests
    can assert exact ranking without downloading a model.
    """

    dims: int = EMBEDDING_DIMS
    lowercase: bool = True

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        payload = text.lower() if self.lowercase else text
        for token in _TOKEN.findall(payload):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dims
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]


def build_embedder(settings: Settings) -> Embedder:
    """Construct the embedder named by ``EMBEDDING_PROVIDER``."""
    provider = settings.embedding_provider
    if provider == "fastembed":
        return FastEmbedEmbedder(
            model_name=settings.embedding_model,
            dims=settings.embedding_dims,
            batch_size=settings.embedding_batch_size,
            cache_dir=settings.embedding_cache_dir,
        )
    if provider == "openai":
        return OpenAICompatEmbedder(
            api_base_url=settings.embedding_api_base_url,
            api_key=settings.embedding_api_key,
            model=settings.embedding_api_model or settings.embedding_model,
            dims=settings.embedding_dims,
            batch_size=settings.embedding_batch_size,
        )
    if provider == "deterministic":
        return DeterministicHashEmbedder(dims=settings.embedding_dims)
    raise EmbeddingError(f"unknown embedding provider: {provider}")
