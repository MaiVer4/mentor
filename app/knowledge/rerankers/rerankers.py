"""Reranker implementations.

- NoOpReranker:             Pass-through; returns the first *top_k* chunks unchanged.
- LocalCrossEncoderReranker: Uses a sentence-transformers CrossEncoder model locally.
                              Falls back to NoOpReranker if the package is not installed.
"""

from __future__ import annotations

import logging
from typing import List, Sequence

from app.core.chunk import Chunk
from app.core.query import Query
from app.core.interfaces.reranker import BaseReranker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# No-op reranker (default fallback)
# ---------------------------------------------------------------------------

class NoOpReranker(BaseReranker):
    """Pass-through reranker that returns the first *top_k* candidates as-is."""

    def rerank(self, chunks: Sequence[Chunk], query: Query, top_k: int) -> List[Chunk]:
        return list(chunks)[:top_k]


# ---------------------------------------------------------------------------
# Local Cross-Encoder reranker (optional dependency)
# ---------------------------------------------------------------------------

class LocalCrossEncoderReranker(BaseReranker):
    """Reranker using a sentence-transformers CrossEncoder.

    If ``sentence_transformers`` is not installed the instance degrades
    transparently to a NoOp and logs a warning so the system keeps working.

    Args:
        model_name: HuggingFace model identifier for the CrossEncoder.
                    Default: ``cross-encoder/ms-marco-MiniLM-L-6-v2``
    """

    _DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or self._DEFAULT_MODEL
        self._model = None
        self._available = False
        self._try_load()

    def _try_load(self) -> None:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
            self._model = CrossEncoder(self._model_name)
            self._available = True
            logger.info("LocalCrossEncoderReranker loaded: %s", self._model_name)
        except ImportError:
            logger.warning(
                "sentence-transformers not installed. "
                "LocalCrossEncoderReranker will act as a NoOpReranker. "
                "Install it with: pip install sentence-transformers"
            )
        except Exception as exc:
            logger.warning(
                "Failed to load CrossEncoder model '%s': %s. Falling back to NoOp.",
                self._model_name,
                exc,
            )

    def rerank(self, chunks: Sequence[Chunk], query: Query, top_k: int) -> List[Chunk]:
        if not self._available or not chunks:
            return list(chunks)[:top_k]

        # Build (query, passage) pairs for the CrossEncoder
        pairs = [(query.text, chunk.text) for chunk in chunks]
        try:
            scores = self._model.predict(pairs)
        except Exception as exc:
            logger.warning("CrossEncoder predict failed: %s. Returning unsorted.", exc)
            return list(chunks)[:top_k]

        # Attach cross-encoder score and sort
        scored = sorted(
            zip(scores, chunks),
            key=lambda x: float(x[0]),
            reverse=True,
        )
        result = []
        for score, chunk in scored[:top_k]:
            chunk.metadata["rerank_score"] = float(score)
            result.append(chunk)
        return result
