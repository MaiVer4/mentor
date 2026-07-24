import time
import json
from dataclasses import asdict, dataclass, field
from typing import List, Tuple, Dict, Any, Optional
from pathlib import Path

from app.evaluation.dataset import EvaluationItem
from app.evaluation.datasets import EvalDataset, EvalQuery, EvalChunk
from app.evaluation.metrics import (
    build_match_report,
    compute_retrieval_metrics,
    jaccard_token_similarity,
    QueryMetrics,
    DatasetMetrics,
    LatencyTimer,
)
from app.services.query_service import QueryService
from app.core.query import Query
from app.core.retrieval_result import RetrievalResult

# Minimum Jaccard similarity to consider a retrieved chunk as matching an
# expected chunk. 0.65 reduces false positives compared to the previous 0.50.
_DEFAULT_JACCARD_THRESHOLD = 0.65


@dataclass(slots=True)
class EvaluationResult:
    item: EvaluationItem
    retrieved_count: int
    elapsed_ms: float
    total_candidates: int
    recall: float
    matched_keywords: List[str]
    success: bool
    top_snippet: str = ""
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["item"] = {
            "id": self.item.id,
            "question": self.item.question,
            "expected_keywords": self.item.expected_keywords,
            "description": self.item.description,
        }
        return data


class Evaluator:
    """Keyword-based evaluation for individual items."""
    
    def __init__(self, query_service: QueryService, recall_threshold: float = 0.5):
        self.query_service = query_service
        self.recall_threshold = recall_threshold

    def evaluate(self, items: List[EvaluationItem]) -> List[EvaluationResult]:
        results: List[EvaluationResult] = []

        for item in items:
            start = time.perf_counter()
            retrieval = self.query_service.retrieve(Query(text=item.question, filters={}, max_results=5))
            elapsed_ms = (time.perf_counter() - start) * 1000

            joined_text = "\n".join(chunk.text for chunk in retrieval.chunks)
            match_report = build_match_report(joined_text, item.expected_keywords)
            success = match_report["recall"] >= self.recall_threshold
            top_snippet = retrieval.chunks[0].text.strip() if retrieval.chunks else ""

            results.append(
                EvaluationResult(
                    item=item,
                    retrieved_count=len(retrieval.chunks),
                    elapsed_ms=elapsed_ms,
                    total_candidates=retrieval.total_candidates,
                    recall=match_report["recall"],
                    matched_keywords=match_report["matched_keywords"],
                    success=success,
                    top_snippet=top_snippet,
                    details={
                        "query": item.question,
                        "filters": retrieval.query.filters,
                        "top_chunk_path": retrieval.chunks[0].path if retrieval.chunks else None,
                    },
                )
            )

        return results


class EvaluationEngine:
    """Runs evaluation and computes metrics for RAG system over complete datasets."""

    def __init__(
        self,
        dataset: EvalDataset,
        query_service: QueryService,
        jaccard_threshold: float = _DEFAULT_JACCARD_THRESHOLD,
    ):
        self.dataset = dataset
        self.query_service = query_service
        self.jaccard_threshold = jaccard_threshold

    def evaluate_query(self, eval_query: EvalQuery) -> Tuple[QueryMetrics, List[str]]:
        """Evaluate a single query.

        Fuzzy matching via Jaccard token similarity:
        - For each retrieved chunk, we look for the best-matching expected
          chunk by computing token-level Jaccard similarity.
        - If the best match exceeds ``_JACCARD_THRESHOLD``, we count it as a hit
          and record the expected chunk's ID (preserving ordered ranking for MRR/NDCG).

        Returns:
            Tuple of (QueryMetrics, retrieved_texts) for detailed analysis
        """
        # Time the query execution
        with LatencyTimer() as timer:
            query = Query(
                text=eval_query.text,
                filters={},
                max_results=10,  # retrieve more candidates to improve recall evaluation
            )
            result: RetrievalResult = self.query_service.retrieve(query)

        # Map retrieved chunks → expected IDs (ordered, for MRR/NDCG)
        retrieved_ids: List[str] = []
        retrieved_texts: List[str] = []
        used_expected_ids: set = set()

        for chunk in (result.chunks or []):
            best_id: str | None = None
            best_sim: float = self.jaccard_threshold  # must exceed threshold

            for expected_chunk in self.dataset.chunks:
                if expected_chunk.id in used_expected_ids:
                    continue  # don't double-count the same expected chunk
                sim = jaccard_token_similarity(chunk.text, expected_chunk.text)
                if sim > best_sim:
                    best_sim = sim
                    best_id = expected_chunk.id

            if best_id is not None:
                retrieved_ids.append(best_id)
                retrieved_texts.append(chunk.text)
                used_expected_ids.add(best_id)
            # Chunks that don't match any expected chunk are still counted as
            # retrieved (they are false positives that hurt precision).
            elif chunk.text.strip():
                retrieved_ids.append(f"__fp_{chunk.id}")  # false-positive sentinel

        # Compute retrieval metrics
        retrieval_metrics = compute_retrieval_metrics(
            retrieved_ids=retrieved_ids,
            expected_ids=eval_query.expected_chunk_ids,
        )

        # Create query metrics
        query_metrics = QueryMetrics(
            query_id=eval_query.id,
            query_text=eval_query.text,
            retrieval=retrieval_metrics,
            latency_ms=timer.elapsed_ms,
            retrieved_count=len(result.chunks or []),
            expected_count=len(eval_query.expected_chunk_ids),
            answer_length=sum(len(t) for t in retrieved_texts),
            retrieved_ids=retrieved_ids,
            expected_ids=eval_query.expected_chunk_ids,
        )

        return query_metrics, retrieved_texts

    def evaluate_dataset(self) -> DatasetMetrics:
        """Evaluate entire dataset and aggregate metrics."""
        dataset_metrics = DatasetMetrics(
            dataset_name=self.dataset.name,
            total_queries=len(self.dataset.queries),
        )

        for eval_query in self.dataset.queries:
            query_metrics, _ = self.evaluate_query(eval_query)
            dataset_metrics.add_query(query_metrics)

        return dataset_metrics

    @staticmethod
    def format_report(metrics: DatasetMetrics) -> str:
        """Format metrics as human-readable report."""
        lines = [
            f"\n{'='*60}",
            f"EVALUATION REPORT: {metrics.dataset_name}",
            f"{'='*60}",
            f"Total queries: {metrics.total_queries}",
            f"\nAggregate Metrics:",
            f"  Precision (avg):  {metrics.avg_precision:.4f}",
            f"  Recall (avg):     {metrics.avg_recall:.4f}",
            f"  F1-Score (avg):   {metrics.avg_f1:.4f}",
            f"  MRR (avg):        {metrics.avg_mrr:.4f}",
            f"  NDCG (avg):       {metrics.avg_ndcg:.4f}",
            f"  Hit Rate (avg):   {metrics.avg_hit_rate:.4f}",
            f"  Latency (avg):    {metrics.avg_latency_ms:.2f}ms",
            f"\n{'─'*60}",
            f"Per-Query Breakdown:",
            f"{'─'*60}",
        ]

        for q in metrics.queries:
            lines.append(f"\n[{q.query_id}] {q.query_text[:60]}")
            lines.append(
                f"  P={q.retrieval.precision:.3f}  R={q.retrieval.recall:.3f}  "
                f"F1={q.retrieval.f1:.3f}  MRR={q.retrieval.mrr:.3f}  "
                f"NDCG={q.retrieval.ndcg:.3f}  HR={q.retrieval.hit_rate:.0f}"
            )
            lines.append(
                f"  Latency: {q.latency_ms:.2f}ms | "
                f"Retrieved: {q.retrieved_count}/{q.expected_count}"
            )

        lines.append(f"\n{'='*60}\n")
        return "\n".join(lines)
