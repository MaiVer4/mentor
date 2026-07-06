"""Core evaluation engine for RAG system benchmarking."""

from app.evaluation.datasets import EvalDataset, EvalQuery, EvalChunk
from app.evaluation.metrics import (
    compute_retrieval_metrics,
    QueryMetrics,
    DatasetMetrics,
    LatencyTimer
)
from app.core.query import Query
from app.core.retrieval_result import RetrievalResult
from app.services.query_service import QueryService
from typing import List, Tuple
import json
from pathlib import Path


class EvaluationEngine:
    """Runs evaluation and computes metrics for RAG system."""
    
    def __init__(self, dataset: EvalDataset, query_service: QueryService):
        self.dataset = dataset
        self.query_service = query_service
    
    def evaluate_query(self, eval_query: EvalQuery) -> Tuple[QueryMetrics, List[str]]:
        """Evaluate a single query.
        
        Returns:
            Tuple of (QueryMetrics, retrieved_text) for detailed analysis
        """
        # Time the query execution
        with LatencyTimer() as timer:
            query = Query(
                text=eval_query.text,
                filters={},
                max_results=5
            )
            result: RetrievalResult = self.query_service.retrieve(query)
        
        # Extract retrieved chunk IDs (by matching text)
        retrieved_ids = []
        retrieved_texts = []
        
        if result.chunks:
            for chunk in result.chunks:
                # Match chunks by text content
                for expected_chunk in self.dataset.chunks:
                    if chunk.text.strip() == expected_chunk.text.strip():
                        retrieved_ids.append(expected_chunk.id)
                        retrieved_texts.append(chunk.text)
                        break
        
        # Compute retrieval metrics
        retrieval_metrics = compute_retrieval_metrics(
            retrieved_ids=retrieved_ids,
            expected_ids=eval_query.expected_chunk_ids
        )
        
        # Create query metrics
        query_metrics = QueryMetrics(
            query_id=eval_query.id,
            query_text=eval_query.text,
            retrieval=retrieval_metrics,
            latency_ms=timer.elapsed_ms,
            retrieved_count=len(retrieved_ids),
            expected_count=len(eval_query.expected_chunk_ids),
            answer_length=sum(len(t) for t in retrieved_texts),
            retrieved_ids=retrieved_ids,
            expected_ids=eval_query.expected_chunk_ids
        )
        
        return query_metrics, retrieved_texts
    
    def evaluate_dataset(self) -> DatasetMetrics:
        """Evaluate entire dataset and aggregate metrics."""
        dataset_metrics = DatasetMetrics(
            dataset_name=self.dataset.name,
            total_queries=len(self.dataset.queries)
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
            f"  Latency (avg):    {metrics.avg_latency_ms:.2f}ms",
            f"\n{'─'*60}",
            f"Per-Query Breakdown:",
            f"{'─'*60}",
        ]
        
        for q in metrics.queries:
            lines.append(f"\n[{q.query_id}] {q.query_text[:60]}")
            lines.append(f"  Precision: {q.retrieval.precision:.4f} | Recall: {q.retrieval.recall:.4f} | F1: {q.retrieval.f1:.4f}")
            lines.append(f"  Latency: {q.latency_ms:.2f}ms | Retrieved: {q.retrieved_count}/{q.expected_count}")
        
        lines.append(f"\n{'='*60}\n")
        return "\n".join(lines)
