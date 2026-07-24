"""Evaluation metrics for RAG system.

Implements standard IR metrics:
- Precision@k, Recall@k, F1
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG)
- Hit Rate (HR)
- Latency (ms)
"""

from dataclasses import dataclass, field
from typing import List, Set, Dict, Any, Optional
from enum import Enum
import math
import time
from datetime import datetime


class MetricType(Enum):
    """Types of evaluation metrics."""
    RETRIEVAL_PRECISION = "retrieval_precision"
    RETRIEVAL_RECALL = "retrieval_recall"
    RETRIEVAL_F1 = "retrieval_f1"
    RETRIEVAL_MRR = "retrieval_mrr"
    RETRIEVAL_NDCG = "retrieval_ndcg"
    RETRIEVAL_HIT_RATE = "retrieval_hit_rate"
    LATENCY_MS = "latency_ms"
    ANSWER_LENGTH = "answer_length"


@dataclass
class RetrievalMetrics:
    """Comprehensive metrics for retrieval quality."""
    precision: float      # of retrieved chunks, how many are relevant
    recall: float         # of relevant chunks, how many were retrieved
    f1: float             # harmonic mean of precision and recall
    mrr: float = 0.0      # reciprocal rank of first relevant hit
    ndcg: float = 0.0     # normalized discounted cumulative gain
    hit_rate: float = 0.0 # 1 if any relevant chunk was retrieved, else 0

    def __post_init__(self):
        for name, val in [
            ("precision", self.precision),
            ("recall", self.recall),
            ("f1", self.f1),
            ("mrr", self.mrr),
            ("ndcg", self.ndcg),
            ("hit_rate", self.hit_rate),
        ]:
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val}")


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
        mapping = {
            MetricType.RETRIEVAL_PRECISION: self.retrieval.precision,
            MetricType.RETRIEVAL_RECALL: self.retrieval.recall,
            MetricType.RETRIEVAL_F1: self.retrieval.f1,
            MetricType.RETRIEVAL_MRR: self.retrieval.mrr,
            MetricType.RETRIEVAL_NDCG: self.retrieval.ndcg,
            MetricType.RETRIEVAL_HIT_RATE: self.retrieval.hit_rate,
            MetricType.LATENCY_MS: self.latency_ms,
            MetricType.ANSWER_LENGTH: float(self.answer_length),
        }
        if metric_type not in mapping:
            raise ValueError(f"Unknown metric: {metric_type}")
        return mapping[metric_type]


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
    avg_mrr: float = 0.0
    avg_ndcg: float = 0.0
    avg_hit_rate: float = 0.0
    avg_latency_ms: float = 0.0

    # Metadata
    created_at: datetime = field(default_factory=datetime.now)

    def _compute_aggregates(self):
        """Compute aggregate metrics from all queries."""
        if not self.queries:
            return
        n = len(self.queries)
        self.avg_precision = sum(q.retrieval.precision for q in self.queries) / n
        self.avg_recall = sum(q.retrieval.recall for q in self.queries) / n
        self.avg_f1 = sum(q.retrieval.f1 for q in self.queries) / n
        self.avg_mrr = sum(q.retrieval.mrr for q in self.queries) / n
        self.avg_ndcg = sum(q.retrieval.ndcg for q in self.queries) / n
        self.avg_hit_rate = sum(q.retrieval.hit_rate for q in self.queries) / n
        self.avg_latency_ms = sum(q.latency_ms for q in self.queries) / n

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
                "avg_mrr": round(self.avg_mrr, 4),
                "avg_ndcg": round(self.avg_ndcg, 4),
                "avg_hit_rate": round(self.avg_hit_rate, 4),
                "avg_latency_ms": round(self.avg_latency_ms, 2),
            },
            "queries": [
                {
                    "id": q.query_id,
                    "text": q.query_text,
                    "precision": round(q.retrieval.precision, 4),
                    "recall": round(q.retrieval.recall, 4),
                    "f1": round(q.retrieval.f1, 4),
                    "mrr": round(q.retrieval.mrr, 4),
                    "ndcg": round(q.retrieval.ndcg, 4),
                    "hit_rate": round(q.retrieval.hit_rate, 4),
                    "latency_ms": round(q.latency_ms, 2),
                    "retrieved": len(q.retrieved_ids),
                    "expected": len(q.expected_ids),
                }
                for q in self.queries
            ],
            "timestamp": self.created_at.isoformat(),
        }


# ---------------------------------------------------------------------------
# Core metric computation
# ---------------------------------------------------------------------------

def compute_retrieval_metrics(
    retrieved_ids: List[str],
    expected_ids: List[str],
) -> RetrievalMetrics:
    """Compute Precision, Recall, F1, MRR, NDCG, Hit Rate.

    Args:
        retrieved_ids: Ordered list of retrieved chunk IDs (rank 1 = index 0).
        expected_ids:  Ground-truth relevant chunk IDs.
    """
    retrieved_list = list(retrieved_ids)
    expected_set = set(expected_ids)

    # --- Precision & Recall ---
    if not retrieved_list:
        precision = 0.0
    else:
        hits = sum(1 for r in retrieved_list if r in expected_set)
        precision = hits / len(retrieved_list)

    if not expected_set:
        recall = 1.0  # vacuous truth
    else:
        hits = sum(1 for r in retrieved_list if r in expected_set)
        recall = hits / len(expected_set)

    # --- F1 ---
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)

    # --- MRR ---
    mrr = 0.0
    for rank, rid in enumerate(retrieved_list, start=1):
        if rid in expected_set:
            mrr = 1.0 / rank
            break

    # --- NDCG ---
    dcg = 0.0
    for rank, rid in enumerate(retrieved_list, start=1):
        if rid in expected_set:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_size = min(len(expected_set), len(retrieved_list)) or len(expected_set)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_size))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    # --- Hit Rate ---
    hit_rate = 1.0 if any(r in expected_set for r in retrieved_list) else 0.0

    return RetrievalMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        mrr=mrr,
        ndcg=ndcg,
        hit_rate=hit_rate,
    )


# ---------------------------------------------------------------------------
from app.core.text_utils import jaccard_token_similarity



# ---------------------------------------------------------------------------
# Latency context manager
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Legacy helpers (preserved for backward compatibility)
# ---------------------------------------------------------------------------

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
