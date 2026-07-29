"""QueryService: orchestrates retrieval + prompt building + observability logging.

Integrates Phase 3 Adaptive features:
- Semantic Cache (Jaccard token similarity)
- Self-Query Filter Extraction (automatic metadata tagging)
- Hypothetical Document Embeddings (HyDE)
- Multi-Query Retrieval expansion
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

from app.config.settings import Settings
from app.core.query import Query
from app.core.answer import Answer
from app.core.retrieval_result import RetrievalResult
from app.config.domain_glossary import STOPWORDS
from app.core.chunk import Chunk
from app.knowledge.engine import KnowledgeEngine
from app.knowledge.builders.prompt_builder import PromptBuilder
from app.knowledge.query_processor import QueryProcessor
from app.knowledge.semantic_cache import SemanticCache

logger = logging.getLogger(__name__)


class QueryService:
    """Facade that combines retrieval, prompt building, and observability.

    Args:
        engine:          KnowledgeEngine instance.
        prompt_builder:  PromptBuilder instance.
        observability_path: Path to the JSON-lines observability log file.
        query_processor: Optional QueryProcessor instance.
        settings:        Optional Settings instance.
    """

    def __init__(
        self,
        engine: KnowledgeEngine,
        prompt_builder: Optional[PromptBuilder] = None,
        observability_path: Optional[str] = None,
        query_processor: Optional[QueryProcessor] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.engine = engine
        self.prompt_builder = prompt_builder or PromptBuilder()
        self._obs_path = observability_path
        self.settings = settings or Settings()
        self.processor = query_processor or QueryProcessor(settings=self.settings)

        # Initialize Semantic Cache persists in storage/semantic_cache.json
        self.cache = None
        if self.settings.use_semantic_cache:
            self.cache = SemanticCache(
                cache_path=self.settings.semantic_cache_path,
                similarity_threshold=self.settings.semantic_cache_threshold,
            )

    def retrieve(self, query: Query) -> RetrievalResult:
        start_time = time.perf_counter()

        # 1. Semantic Cache Lookup
        cached_result = self._lookup_cache(query, start_time)
        if cached_result:
            return cached_result

        # 2. Fast Direct Lookup First (Modo Conservador)
        search_query, extracted_filters = self._perform_direct_retrieval_setup(query)
        retrieved_res = self.engine.retrieve(search_query)
        final_chunks = retrieved_res.chunks
        total_candidates = retrieved_res.total_candidates

        # Evaluate confidence of direct match using raw dense_score (cosine similarity)
        has_strong_match = self._evaluate_direct_match_confidence(final_chunks)

        hyde_applied = False
        multi_query_applied = False

        # 3. If no strong match, trigger Expansive Mode (HyDE + Multi-Query)
        if not has_strong_match and (self.settings.use_hyde or self.settings.use_multi_query):
            logger.info("Weak direct match. Triggering expansive retrieval mode.")
            final_chunks, total_candidates, hyde_applied, multi_query_applied = self._perform_expansive_retrieval(
                query, search_query
            )

        # Apply confidence gate
        final_chunks = self._apply_confidence_gate(final_chunks, query.text)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        metadata = {
            "cache_hit": False,
            "total_candidates": total_candidates,
            "elapsed_ms": round(elapsed_ms, 2),
            "self_query_applied": self.settings.use_self_query,
            "extracted_filters": extracted_filters,
            "hyde_applied": hyde_applied,
            "multi_query_applied": multi_query_applied,
        }

        result = RetrievalResult(
            query=query,
            chunks=final_chunks,
            total_candidates=total_candidates,
            elapsed_ms=elapsed_ms,
            metadata=metadata,
        )

        # 5. Persistent Cache Store
        if self.cache:
            self.cache.store(query, final_chunks)

        self._log_observation(query=query, result=result)
        return result

    # ------------------------------------------------------------------
    # Step Helpers
    # ------------------------------------------------------------------

    def _lookup_cache(self, query: Query, start_time: float) -> RetrievalResult | None:
        if self.cache:
            cached_chunks = self.cache.lookup(query)
            if cached_chunks is not None:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                metadata = {
                    "cache_hit": True,
                    "elapsed_ms": round(elapsed_ms, 2),
                    "total_candidates": len(cached_chunks),
                }
                result = RetrievalResult(
                    query=query,
                    chunks=cached_chunks,
                    total_candidates=len(cached_chunks),
                    elapsed_ms=elapsed_ms,
                    metadata=metadata,
                )
                self._log_observation(query=query, result=result)
                return result
        return None

    def _perform_direct_retrieval_setup(self, query: Query) -> Tuple[Query, Dict[str, Any]]:
        expanded_text = self.processor.expand_query(query.text)
        search_query = Query(
            text=expanded_text,
            filters=query.filters,
            max_results=query.max_results,
        )

        extracted_filters = {}
        if self.settings.use_self_query:
            refined_text, extracted_filters = self.processor.extract_self_query(query.text)
            logger.info("Self-Query extracted filters: %s", extracted_filters)
            merged_filters = {**search_query.filters, **extracted_filters}
            search_query = Query(
                text=self.processor.expand_query(refined_text),
                filters=merged_filters,
                max_results=query.max_results,
            )
        return search_query, extracted_filters

    def _evaluate_direct_match_confidence(self, chunks: List[Chunk]) -> bool:
        if chunks:
            print("\nDEBUG DIRECT MATCH CHUNKS:")
            for c in chunks:
                print(f"  Chunk ID: {c.id}, text: {c.text[:40]}, dense_score: {c.metadata.get('dense_score')}, score: {c.metadata.get('score')}")
            top_dense = max((float(c.metadata.get("dense_score", 0.0)) for c in chunks), default=0.0)
            if top_dense >= 0.55:
                logger.info("Strong direct match found (dense_score: %.3f). Skipping expensive query expansion.", top_dense)
                return True
        return False

    def _perform_expansive_retrieval(
        self,
        query: Query,
        search_query: Query
    ) -> Tuple[List[Chunk], int, bool, bool]:
        active_query = Query(
            text=search_query.text,
            filters=search_query.filters,
            max_results=query.max_results,
        )
        hyde_applied = False
        multi_query_applied = False

        # HyDE
        if self.settings.use_hyde:
            hyde_doc = self.processor.generate_hyde_document(query.text)
            logger.info("HyDE generated document snippet: '%s...'", hyde_doc[:100])
            active_query = Query(
                text=hyde_doc,
                filters=active_query.filters,
                max_results=active_query.max_results,
            )
            hyde_applied = True

        # Multi-Query
        if self.settings.use_multi_query:
            alternatives = self.processor.generate_multi_queries(query.text)
            logger.info("Multi-Query alternative formulations: %s", alternatives)
            multi_query_applied = True

            all_queries = [active_query]
            for alt in alternatives:
                all_queries.append(Query(
                    text=alt,
                    filters=active_query.filters,
                    max_results=active_query.max_results,
                ))

            # Combine & deduplicate
            combined_chunks: Dict[str, Chunk] = {}
            for q in all_queries:
                res = self.engine.retrieve(q)
                for chunk in res.chunks:
                    if chunk.id not in combined_chunks:
                        combined_chunks[chunk.id] = chunk
                    else:
                        existing = combined_chunks[chunk.id]
                        existing_score = float(existing.metadata.get("score", 0.0))
                        new_score = float(chunk.metadata.get("score", 0.0))
                        if new_score > existing_score:
                            combined_chunks[chunk.id] = chunk

            # Re-rank combined candidates
            final_list = list(combined_chunks.values())
            ranked = self.engine.ranker.rank(final_list, active_query)
            max_results = active_query.max_results if active_query.max_results else self.engine.final_top_k

            context_top_n = min(self.engine.rerank_top_n, len(ranked))
            rerank_candidates = ranked[:context_top_n]
            final_chunks = self.engine.reranker.rerank(rerank_candidates, active_query, top_k=max_results)

            # Consolidate neighbors & diversify using public API of decomposed engine components
            final_chunks = self.engine.context_window_expander.expand(final_chunks, self.engine.retrievers)
            final_chunks = self.engine.mmr_diversifier.diversify(final_chunks)
            if self.engine.use_adaptive_top_k:
                final_chunks = self.engine.adaptive_top_k.apply(final_chunks)

            total_candidates = len(combined_chunks)
        else:
            # If only HyDE is enabled, just do retrieve
            retrieved_res = self.engine.retrieve(active_query)
            final_chunks = retrieved_res.chunks
            total_candidates = retrieved_res.total_candidates

        return final_chunks, total_candidates, hyde_applied, multi_query_applied

    def _apply_confidence_gate(self, chunks: List[Chunk], query_text: str) -> List[Chunk]:
        """Abstain from generating an answer when the retrieved evidence is too weak."""
        if not chunks:
            return []

        # Find the highest dense_score (cosine similarity)
        top_dense = max((float(chunk.metadata.get("dense_score", 0.0)) for chunk in chunks), default=0.0)

        # Tokenize query for keyword overlap check
        from app.core.metadata import tokenize_metadata
        query_tokens = tokenize_metadata(query_text)
        stopwords = STOPWORDS
        query_keywords = {t for t in query_tokens if len(t) > 2 and t not in stopwords}

        # Calculate overlap with top chunks
        has_overlap = False
        if query_keywords:
            for chunk in chunks[:3]:  # check top 3 chunks
                chunk_tokens = tokenize_metadata(chunk.text)
                if query_keywords & chunk_tokens:
                    has_overlap = True
                    break
        else:
            # If query has no keywords (e.g. too short), count as having overlap to avoid blocking
            has_overlap = True

        # Confidence decision:
        # 1. If the semantic similarity is very low (< 0.28) and no keywords match, it's noise.
        # 2. If it's completely out-of-domain (score < 0.24), abort.
        if top_dense < 0.28 and not has_overlap:
            logger.info("Confidence Gate: Low-confidence semantic match (top dense %.3f) and zero keyword overlap. Abstaining.", top_dense)
            return []

        if top_dense < 0.24:
            logger.info("Confidence Gate: Top dense score %.3f is below absolute minimum threshold (0.24). Abstaining.", top_dense)
            return []

        return chunks

    def prepare_prompt(self, query: Query) -> Tuple[str, RetrievalResult]:
        result = self.retrieve(query)
        prompt = self.prompt_builder.build(query, result.chunks)
        return prompt, result

    def create_answer(
        self,
        prompt: str,
        response_text: str,
        retrieval_result: RetrievalResult,
    ) -> Answer:
        metadata = {
            "query": retrieval_result.query.text,
            "retrieved_chunks": [chunk.id for chunk in retrieval_result.chunks],
            **retrieval_result.metadata,
        }

        # Append source citations if chunks exist and it's not a fallback response
        abstention_msg = "No encontré información suficiente"
        if retrieval_result.chunks and abstention_msg not in response_text:
            sources_list = []
            for chunk in retrieval_result.chunks:
                path = chunk.path or chunk.metadata.get("path", "")
                if not path:
                    from app.core.metadata import breadcrumbs_to_str
                    path = breadcrumbs_to_str(chunk.breadcrumbs or chunk.metadata.get("breadcrumbs"))
                if not path:
                    path = "Documentación"

                snippet = chunk.text.strip().replace("\n", " ")
                if len(snippet) > 80:
                    snippet = snippet[:80] + "..."
                sources_list.append(f"- **[{path}]**: \"{snippet}\"")

            if sources_list:
                sources_block = "\n\n**Fuentes y Evidencias Citadas:**\n" + "\n".join(sources_list)
                response_text = response_text.rstrip() + sources_block

        return Answer(prompt=prompt, response_text=response_text, metadata=metadata)

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    def _log_observation(self, query: Query, result: RetrievalResult) -> None:
        """Append a query observation record to the JSON-lines log file."""
        if not self._obs_path:
            return
        try:
            record: Dict[str, Any] = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "query": query.text,
                "filters": query.filters,
                "retrieved": len(result.chunks),
                "total_candidates": result.total_candidates,
                "elapsed_ms": round(result.elapsed_ms, 2),
                "cache_hit": result.metadata.get("cache_hit", False),
                "self_query": result.metadata.get("self_query_applied", False),
                "hyde": result.metadata.get("hyde_applied", False),
                "multi_query": result.metadata.get("multi_query_applied", False),
            }
            path = Path(self._obs_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:
            logger.debug("Observability log write failed: %s", exc)
