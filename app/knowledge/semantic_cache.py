"""SemanticCache: persistent Jaccard-based semantic cache for retrieval results."""

import re
import json
import logging
from pathlib import Path

from typing import Dict, List, Optional, Tuple, Any

from app.core.chunk import Chunk
from app.core.query import Query
from app.core.retrieval_result import RetrievalResult

logger = logging.getLogger(__name__)


from app.core.text_utils import jaccard_token_similarity as _jaccard_token_similarity



class SemanticCache:
    def __init__(self, cache_path: str, similarity_threshold: float = 0.88):
        self.cache_path = cache_path
        self.threshold = similarity_threshold
        self._cache: List[Dict[str, Any]] = []
        self._load_cache()

    def _load_cache(self) -> None:
        """Loads cached queries from a persistent JSON file."""
        path = Path(self.cache_path)
        if not path.exists():
            self._cache = []
            return
        try:
            with path.open("r", encoding="utf-8") as f:
                self._cache = json.load(f)
            logger.info("SemanticCache loaded %d queries from %s", len(self._cache), self.cache_path)
        except Exception as exc:
            logger.warning("Failed to load SemanticCache from %s: %s", self.cache_path, exc)
            self._cache = []

    def _save_cache(self) -> None:
        """Persists the cache to a JSON file."""
        path = Path(self.cache_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as f:
                json.dump(self._cache, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            logger.warning("Failed to save SemanticCache to %s: %s", self.cache_path, exc)

    def lookup(self, query: Query) -> Optional[List[Chunk]]:
        """Looks up a query in the cache. Returns matching Chunks if Jaccard similarity exceeds threshold."""
        query_text = query.text.strip().lower()
        if not query_text:
            return None

        best_sim = 0.0
        best_match = None

        for entry in self._cache:
            cached_text = entry.get("query_text", "")
            # Check filters match exactly
            cached_filters = entry.get("filters", {})
            if query.filters != cached_filters:
                continue

            sim = _jaccard_token_similarity(query_text, cached_text)
            if sim > best_sim:
                best_sim = sim
                best_match = entry

        if best_match and best_sim >= self.threshold:
            logger.info("SemanticCache HIT (sim=%.2f) for query: '%s'", best_sim, query.text)
            # Reconstruct Chunk objects from serialized data
            chunks = []
            for item in best_match.get("chunks", []):
                chunks.append(Chunk(
                    id=item["id"],
                    document_id=item["document_id"],
                    text=item["text"],
                    path=item.get("path", "ROOT") or "ROOT",
                    breadcrumbs=item.get("breadcrumbs", []),
                    metadata=item.get("metadata", {}),
                ))
            return chunks

        return None

    def store(self, query: Query, chunks: List[Chunk]) -> None:
        """Stores query and its retrieved Chunks in persistent cache."""
        query_text = query.text.strip().lower()
        if not query_text:
            return

        # Check if already exists exactly to avoid duplicate entries
        for entry in self._cache:
            if entry.get("query_text") == query_text and entry.get("filters") == query.filters:
                return

        serialized_chunks = [
            {
                "id": c.id,
                "document_id": c.document_id,
                "text": c.text,
                "path": c.path,
                "breadcrumbs": c.breadcrumbs,
                "metadata": c.metadata,
            }
            for c in chunks
        ]

        self._cache.append({
            "query_text": query_text,
            "filters": query.filters,
            "chunks": serialized_chunks,
        })
        # Keep cache size capped to prevent unbound growth (e.g. max 100 entries)
        if len(self._cache) > 100:
            self._cache.pop(0)

        self._save_cache()
