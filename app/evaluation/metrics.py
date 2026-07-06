"""Evaluation metrics for RAG system."""

from dataclasses import dataclass, field
from typing import List, Set, Dict, Any
from enum import Enum
import time
from datetime import datetime


class MetricType(Enum):
    """Types of evaluation metrics."""
    RETRIEVAL_PRECISION = "retrieval_precision"
    RETRIEVAL_RECALL = "retrieval_recall"
    RETRIEVAL_F1 = "retrieval_f1"
    LATENCY_MS = "latency_ms"
    ANSWER_LENGTH = "answer_length"


@dataclass
class RetrievalMetrics:
    """Metrics for retrieval quality."""
    precision: float  # of retrieved chunks, how many are relevant
    recall: float     # of relevant chunks, how many were retrieved
    f1: float        # harmonic mean of precision and recall
    
    def __post_init__(self):
        if not (0 <= self.precision <= 1):
            raise ValueError(f"Precision must be 0-1, got {self.precision}")
        if not (0 <= self.recall <= 1):
            raise ValueError(f"Recall must be 0-1, got {self.recall}")
        if not (0 <= self.f1 <= 1):
            raise ValueError(f"F1 must be 0-1, got {self.f1}")


@dataclass
class QueryMetrics:
    """Metrics for a single query evaluation."""
    query_id: str
    query_text: str
    
    # Retrieval quality
    retrieval: RetrievalMetrics
    
    # Latency
    latency_ms: float
    
    # Answer quality indicators
    retrieved_count: int
    expected_count: int
    answer_length: int
    
    # Detailed info
    retrieved_ids: List[str] = field(default_factory=list)
    expected_ids: List[str] = field(default_factory=list)
    
    def get_metric(self, metric_type: MetricType) -> float:
        """Get specific metric value."""
        if metric_type == MetricType.RETRIEVAL_PRECISION:
            return self.retrieval.precision
        elif metric_type == MetricType.RETRIEVAL_RECALL:
            return self.retrieval.recall
        elif metric_type == MetricType.RETRIEVAL_F1:
            return self.retrieval.f1
        elif metric_type == MetricType.LATENCY_MS:
            return self.latency_ms
        elif metric_type == MetricType.ANSWER_LENGTH:
            return self.answer_length
        raise ValueError(f"Unknown metric: {metric_type}")


@dataclass
class DatasetMetrics:
    """Aggregated metrics for entire dataset evaluation."""
    dataset_name: str
    total_queries: int
    queries: List[QueryMetrics] = field(default_factory=list)
    
    # Aggregates
    avg_precision: float = 0.0
    avg_recall: float = 0.0
    avg_f1: float = 0.0
    avg_latency_ms: float = 0.0
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.now)
    
    def _compute_aggregates(self):
        """Compute aggregate metrics from all queries."""
        if not self.queries:
            return
        
        self.avg_precision = sum(q.retrieval.precision for q in self.queries) / len(self.queries)
        self.avg_recall = sum(q.retrieval.recall for q in self.queries) / len(self.queries)
        self.avg_f1 = sum(q.retrieval.f1 for q in self.queries) / len(self.queries)
        self.avg_latency_ms = sum(q.latency_ms for q in self.queries) / len(self.queries)
    
    def add_query(self, metrics: QueryMetrics) -> None:
        """Add query metrics and recompute aggregates."""
        self.queries.append(metrics)
        self._compute_aggregates()
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "dataset": self.dataset_name,
            "total_queries": self.total_queries,
            "summary": {
                "avg_precision": round(self.avg_precision, 4),
                "avg_recall": round(self.avg_recall, 4),
                "avg_f1": round(self.avg_f1, 4),
                "avg_latency_ms": round(self.avg_latency_ms, 2),
            },
            "queries": [
                {
                    "id": q.query_id,
                    "text": q.query_text,
                    "precision": round(q.retrieval.precision, 4),
                    "recall": round(q.retrieval.recall, 4),
                    "f1": round(q.retrieval.f1, 4),
                    "latency_ms": round(q.latency_ms, 2),
                    "retrieved": len(q.retrieved_ids),
                    "expected": len(q.expected_ids),
                }
                for q in self.queries
            ],
            "timestamp": self.created_at.isoformat(),
        }


def compute_retrieval_metrics(
    retrieved_ids: List[str],
    expected_ids: List[str]
) -> RetrievalMetrics:
    """Compute precision, recall, and F1 for retrieval."""
    retrieved_set = set(retrieved_ids)
    expected_set = set(expected_ids)
    
    # Precision: of retrieved, how many are correct
    if len(retrieved_set) == 0:
        precision = 0.0
    else:
        correct = len(retrieved_set & expected_set)
        precision = correct / len(retrieved_set)
    
    # Recall: of expected, how many did we retrieve
    if len(expected_set) == 0:
        recall = 1.0  # vacuous truth
    else:
        correct = len(retrieved_set & expected_set)
        recall = correct / len(expected_set)
    
    # F1: harmonic mean
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    
    return RetrievalMetrics(
        precision=precision,
        recall=recall,
        f1=f1
    )


class LatencyTimer:
    """Context manager for timing operations."""
    
    def __init__(self):
        self.start_time: float = 0
        self.elapsed_ms: float = 0
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed_ms = (time.time() - self.start_time) * 1000


# Legacy functions for backward compatibility
def normalize_text(text: str) -> str:
    return (text or "").lower().strip()


def count_keyword_matches(text: str, expected_keywords: List[str]) -> int:
    normalized = normalize_text(text)
    unique_keywords = {keyword.lower().strip() for keyword in expected_keywords if keyword}
    return sum(1 for keyword in unique_keywords if keyword in normalized)


def keyword_recall(text: str, expected_keywords: List[str]) -> float:
    total = len({keyword.lower().strip() for keyword in expected_keywords if keyword})
    if total == 0:
        return 0.0
    matches = count_keyword_matches(text, expected_keywords)
    return matches / total


def build_match_report(text: str, expected_keywords: List[str]) -> Dict[str, object]:
    normalized = normalize_text(text)
    found = [keyword for keyword in expected_keywords if keyword.lower().strip() in normalized]
    return {
        "expected_keywords": expected_keywords,
        "matched_keywords": sorted(set(found)),
        "recall": keyword_recall(text, expected_keywords),
    }
