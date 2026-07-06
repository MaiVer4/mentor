import time
from dataclasses import asdict, dataclass, field
from typing import List

from app.evaluation.dataset import EvaluationItem
from app.evaluation.metrics import build_match_report
from app.services.query_service import QueryService
from app.core.query import Query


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
