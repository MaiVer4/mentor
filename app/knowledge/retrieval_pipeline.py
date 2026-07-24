import logging
import re
from typing import List, Dict, Any, Optional
from app.core.chunk import Chunk
from app.core.text_utils import tokenize

logger = logging.getLogger(__name__)


class MetadataFilter:
    """Filters chunks based on metadata filters, with progressive relaxation and fallback."""

    def filter(self, chunks: List[Chunk], filters: Dict[str, Any]) -> List[Chunk]:
        if not filters:
            return chunks

        # --- STEP 1: Attempt matching with alias expansion ---
        results = self._match_filters_with_aliases(chunks, filters)
        if len(results) >= 3:
            return results

        # --- STEP 2: Progressive Relaxation - Drop secondary filters ---
        critical_keys = {"actor", "rf", "rnf"}
        relaxed_filters = {k: v for k, v in filters.items() if k in critical_keys}
        if relaxed_filters and relaxed_filters != filters:
            logger.info("Relaxing filters from %s to %s due to low chunk count (%d)", filters, relaxed_filters, len(results))
            relaxed_results = self._match_filters_with_aliases(chunks, relaxed_filters)
            seen = {c.id for c in results}
            for c in relaxed_results:
                if c.id not in seen:
                    results.append(c)
                    seen.add(c.id)
            if len(results) >= 3:
                return results

        # --- STEP 3: Fallback to Fail-Open ---
        logger.warning(
            "Low chunk count (%d) with filters %s — merging unfiltered chunks (fail-open).",
            len(results), filters
        )
        seen = {c.id for c in results}
        for c in chunks:
            if c.id not in seen:
                results.append(c)
                seen.add(c.id)
        return results

    def _match_filters_with_aliases(self, chunks: List[Chunk], filters: Dict[str, Any]) -> List[Chunk]:
        from app.config.domain_glossary import DOMAIN_SYNONYMS
        results: List[Chunk] = []
        for chunk in chunks:
            match = True
            for key, value in filters.items():
                val = chunk.metadata.get(key)
                if val is None:
                    match = False
                    break

                # Case-insensitive comparison supporting comma-separated values & synonyms
                if isinstance(val, str) and isinstance(value, str):
                    val_lower = val.strip().lower()
                    value_lower = value.strip().lower()
                    val_parts = [v.strip() for v in val_lower.split(",")]

                    # Expand filter value using synonyms
                    filter_synonyms = {value_lower}
                    for group in DOMAIN_SYNONYMS:
                        if value_lower == group["canonical"] or value_lower in group["synonyms"]:
                            filter_synonyms.update(group["synonyms"])
                            filter_synonyms.add(group["canonical"])
                            break

                    if not any(syn in val_parts for syn in filter_synonyms):
                        match = False
                        break
                else:
                    if val != value:
                        match = False
                        break
            if match:
                results.append(chunk)
        return results


class ChunkConsolidator:
    """Consolidates chunks from the same document that are sequentially adjacent."""

    def consolidate(self, chunks: List[Chunk]) -> List[Chunk]:
        if not chunks:
            return []

        # Group by document_id
        by_doc: Dict[str, List[Chunk]] = {}
        for chunk in chunks:
            by_doc.setdefault(chunk.document_id, []).append(chunk)

        consolidated: List[Chunk] = []

        for doc_id, doc_chunks in by_doc.items():
            # If a chunk doesn't have "chunk_index", default it to -100 to avoid accidental fusion
            # Sort them by their chunk_index to ensure sequential merging
            doc_chunks.sort(key=lambda c: int(c.metadata.get("chunk_index", -100)))

            merged: List[Chunk] = []
            for chunk in doc_chunks:
                if not merged:
                    merged.append(chunk)
                    continue

                prev = merged[-1]
                prev_idx = int(prev.metadata.get("chunk_index", -100))
                curr_idx = int(chunk.metadata.get("chunk_index", -100))

                # If they are adjacent (differ by exactly 1 or have direct overlap)
                if prev_idx != -100 and curr_idx != -100 and abs(curr_idx - prev_idx) <= 1:
                    # Merge chunk into prev
                    joint_text = f"{prev.text}\n\n[... continuación ...]\n\n{chunk.text}"

                    # Update prev text
                    prev.text = joint_text

                    # The score remains the best (maximum) score
                    prev.metadata["score"] = max(
                        float(prev.metadata.get("score", 0)),
                        float(chunk.metadata.get("score", 0))
                    )
                    if "dense_score" in prev.metadata or "dense_score" in chunk.metadata:
                        prev.metadata["dense_score"] = max(
                            float(prev.metadata.get("dense_score", 0)),
                            float(chunk.metadata.get("dense_score", 0))
                        )

                    prev_types = prev.metadata.get("types", [])
                    curr_types = chunk.metadata.get("types", [])
                    if isinstance(prev_types, list) and isinstance(curr_types, list):
                        prev.metadata["types"] = list(set(prev_types + curr_types))

                    # Update the chunk_index boundary to allow multi-chunk fusions
                    prev.metadata["chunk_index"] = max(prev_idx, curr_idx)
                else:
                    merged.append(chunk)

            consolidated.extend(merged)

        # Re-sort the consolidated list by the original highest score of its merged components
        consolidated.sort(key=lambda c: float(c.metadata.get("score", 0.0)), reverse=True)
        return consolidated


class ContextWindowExpander:
    """Fetches sequentially adjacent chunks for the top results and consolidates them."""

    def __init__(self, consolidator: ChunkConsolidator | None = None):
        self.consolidator = consolidator or ChunkConsolidator()

    def expand(self, chunks: List[Chunk], retrievers: List[Any]) -> List[Chunk]:
        # Find vector store
        vector_store = None
        for r in retrievers:
            if hasattr(r, "vector_store") and hasattr(r.vector_store, "collection"):
                vector_store = r.vector_store
                break

        if not vector_store:
            return chunks

        expanded_pool = list(chunks)
        seen_ids = {c.id for c in expanded_pool}

        for chunk in chunks:
            doc_id = chunk.document_id
            curr_idx = chunk.metadata.get("chunk_index")
            if not doc_id or curr_idx is None:
                continue

            try:
                curr_idx = int(curr_idx)
            except (ValueError, TypeError):
                continue

            # Query Chroma for all chunks in the same document
            try:
                result = vector_store.collection.get(
                    where={"document_id": doc_id},
                    include=["metadatas", "documents"]
                )
            except Exception as e:
                logger.error("Failed to fetch document chunks for context expansion: %s", e)
                continue

            # Parse results
            ids = result.get("ids", [])
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []

            for c_id, text, meta in zip(ids, docs, metas):
                if c_id in seen_ids:
                    continue
                try:
                    c_idx = int(meta.get("chunk_index", -100))
                except (ValueError, TypeError):
                    continue
                # If it's a direct neighbor (index diff <= 1)
                if abs(c_idx - curr_idx) <= 1:
                    # Build Chunk
                    from app.core.metadata import normalize_breadcrumbs
                    breadcrumbs = normalize_breadcrumbs(meta.get("breadcrumbs"))
                    meta_copy = dict(meta or {})
                    meta_copy["score"] = float(chunk.metadata.get("score", 0.0)) - 0.01
                    neighbor_chunk = Chunk(
                        id=c_id,
                        document_id=doc_id,
                        text=text or "",
                        path=meta.get("path", "ROOT"),
                        breadcrumbs=breadcrumbs,
                        metadata=meta_copy,
                    )
                    expanded_pool.append(neighbor_chunk)
                    seen_ids.add(c_id)

        # Consolidate adjacent chunks
        return self.consolidator.consolidate(expanded_pool)


class MMRDiversifier:
    """Applies a metadata-driven diversity filter (MMR Proxy) to penalize redundancy."""

    def diversify(self, chunks: List[Chunk]) -> List[Chunk]:
        if not chunks:
            return []

        selected: List[Chunk] = []
        candidates = list(chunks)

        while candidates:
            best_idx = -1
            best_mmr_score = -999999.0

            for idx, c in enumerate(candidates):
                # Relevance is the current score
                relevance = float(c.metadata.get("score", 0.0))

                # Redundancy penalties
                doc_occurrences = sum(1 for s in selected if s.document_id == c.document_id)
                sec_occurrences = sum(
                    1 for s in selected
                    if s.metadata.get("section") == c.metadata.get("section")
                )

                # Penalize redundant sources dynamically
                penalty = (doc_occurrences * 1.5) + (sec_occurrences * 0.8)
                mmr_score = relevance - penalty

                if mmr_score > best_mmr_score:
                    best_mmr_score = mmr_score
                    best_idx = idx

            selected.append(candidates.pop(best_idx))

        return selected


class AdaptiveTopK:
    """Applies an Adaptive Top-K cut based on score differences."""

    def apply(self, chunks: List[Chunk]) -> List[Chunk]:
        if len(chunks) <= 3:
            return chunks

        scores = []
        for c in chunks:
            raw_score = c.metadata.get("score", 0.0)
            try:
                scores.append(float(raw_score))
            except (TypeError, ValueError):
                scores.append(0.0)

        max_score = scores[0]
        if max_score <= 0.0:
            return chunks

        # Calculate score drops between consecutive items
        drops = [scores[i] - scores[i + 1] for i in range(len(scores) - 1)]
        avg_drop = sum(drops) / len(drops) if drops else 0.0

        elbow_idx = -1
        for i, drop in enumerate(drops):
            # If the drop is > 15% of max score and considerably larger than average drop
            rel_drop = drop / max_score if max_score > 0 else 0
            if rel_drop > 0.15 and drop > avg_drop * 2.0:
                candidate_idx = i + 1
                if candidate_idx >= 3:
                    # Chunks with score >= 35.0 are considered too valuable to drop
                    if candidate_idx < len(scores) and scores[candidate_idx] < 35.0:
                        elbow_idx = candidate_idx
                        break

        if elbow_idx != -1:
            logger.info("Adaptive Top-K cut applied: keeping %d out of %d chunks", elbow_idx, len(chunks))
            return chunks[:elbow_idx]

        return chunks


class QualityFilter:
    """Filters out low-quality candidates (empty, near-duplicate, or structural stubs)."""

    def filter(self, chunks: List[Chunk]) -> List[Chunk]:
        clean_chunks = []
        seen_token_sets = []

        for c in chunks:
            text = (c.text or "").strip()
            if not text:
                continue

            # Tokenize text for Jaccard word set similarity
            words = set(tokenize(text))
            if not words:
                continue

            # Fuzzy duplicate check (Jaccard > 70%)
            is_duplicate = False
            for seen_set in seen_token_sets:
                intersection = words & seen_set
                union = words | seen_set
                jaccard = len(intersection) / len(union) if union else 0.0
                if jaccard > 0.70:
                    is_duplicate = True
                    break

            if is_duplicate:
                continue

            # Filter short structural/header stubs
            words_count = len(text.split())
            types = c.metadata.get("types", []) or []
            heading_count = sum(1 for t in types if t and str(t).startswith("heading_"))
            para_count = sum(1 for t in types if t and str(t) == "paragraph")

            if heading_count > para_count and words_count < 15:
                continue  # Discard short structural stubs with little content

            # Filter chunks marked as templates
            if c.metadata.get("is_template"):
                continue

            seen_token_sets.append(words)
            clean_chunks.append(c)

        return clean_chunks
