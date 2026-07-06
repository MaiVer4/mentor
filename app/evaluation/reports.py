import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

from app.evaluation.evaluator import EvaluationResult


def summarize_results(results: List[EvaluationResult]) -> Dict[str, object]:
    total = len(results)
    successes = sum(1 for result in results if result.success)
    average_recall = sum(result.recall for result in results) / total if total else 0.0
    average_retrieved = sum(result.retrieved_count for result in results) / total if total else 0.0
    average_time_ms = sum(result.elapsed_ms for result in results) / total if total else 0.0

    return {
        "questions": total,
        "success_count": successes,
        "success_rate": successes / total if total else 0.0,
        "average_recall": average_recall,
        "average_retrieved_chunks": average_retrieved,
        "average_latency_ms": average_time_ms,
    }


def render_summary(summary: Dict[str, object]) -> str:
    lines = [
        f"Preguntas: {summary['questions']}",
        f"Respuestas correctas: {summary['success_count']} ({summary['success_rate']:.0%})",
        f"Recall promedio: {summary['average_recall']:.2f}",
        f"Chunks promedio recuperados: {summary['average_retrieved_chunks']:.2f}",
        f"Latencia promedio (ms): {summary['average_latency_ms']:.2f}",
    ]
    return "\n".join(lines)


def save_report(results: List[EvaluationResult], path: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "summary": summarize_results(results),
        "items": [asdict(result) for result in results],
    }
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False))
