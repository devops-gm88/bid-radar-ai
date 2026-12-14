"""Cross encoder reranker.

The default is ``Xenova/ms-marco-MiniLM-L-6-v2`` through fastembed, a small
cross encoder that scores a query and a passage together. ``BAAI/bge-reranker-base``
is a heavier alternative that can be selected with RERANK_MODEL.

A reranker returning None means "no opinion": the retriever keeps the fused RRF
order. A reranker that raises is logged and treated the same way, because losing
the answer because a model failed is worse than answering from RRF order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, documents: Sequence[str]) -> list[float] | None:
        ...


class NullReranker:
    """Used when reranking is disabled. Always declines to score."""

    def rerank(self, query: str, documents: Sequence[str]) -> list[float] | None:
        return None


@dataclass
class FastEmbedReranker:
    model_name: str = DEFAULT_RERANK_MODEL
    batch_size: int = 32

    def __post_init__(self) -> None:
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "fastembed reranking is not installed. Run pip install fastembed"
                ) from exc
            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def rerank(self, query: str, documents: Sequence[str]) -> list[float] | None:
        documents = list(documents)
        if not documents:
            return []
        model = self._load()
        scores = list(model.rerank(query, documents, batch_size=self.batch_size))
        return [float(score) for score in scores]


def build_reranker(settings) -> Reranker:
    if not settings.rerank_enabled:
        return NullReranker()
    return FastEmbedReranker(model_name=settings.rerank_model)
