"""Benchmark runner for evaluation framework."""

import json
from pathlib import Path
from typing import Optional
import typer

from app.evaluation.datasets import create_theme_park_dataset, EvalDataset
from app.evaluation.engine import EvaluationEngine
from app.evaluation.metrics import DatasetMetrics, QueryMetrics, compute_retrieval_metrics, LatencyTimer
from app.config.settings import Settings
from app.services.factory import build_services
import random
import time


def build_query_service(settings: Settings):
    """Build QueryService for evaluation using shared application services."""
    services = build_services(settings)
    return services.query_service


def run_benchmark(
    settings: Settings,
    output_path: Optional[str] = None,
    use_mock: bool = True,
    verbose: bool = False
) -> dict:
    """Run benchmark with mock or real data.
    
    Args:
        settings: Configuration settings
        output_path: Optional path to save report JSON
        use_mock: If True, use mock data; if False, use real embeddings
        verbose: If True, print detailed output
    
    Returns:
        Dictionary with summary, details, and report path
    """
    # Load dataset
    dataset = create_theme_park_dataset()
    
    if use_mock:
        # Mock evaluation
        dataset_metrics = _run_mock_benchmark(dataset, verbose)
    else:
        # Real evaluation
        query_service = build_query_service(settings)
        evaluator = EvaluationEngine(dataset, query_service)
        dataset_metrics = evaluator.evaluate_dataset()
    
    # Save report if requested
    report_path = output_path or str(Path(settings.evaluation_report_path))
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(dataset_metrics.to_dict(), f, ensure_ascii=False, indent=2)
    
    return {
        "summary": {
            "precision": dataset_metrics.avg_precision,
            "recall": dataset_metrics.avg_recall,
            "f1": dataset_metrics.avg_f1,
            "latency_ms": dataset_metrics.avg_latency_ms,
            "total_queries": len(dataset_metrics.queries),
        },
        "details": dataset_metrics.to_dict(),
        "report_path": report_path,
    }


def _run_mock_benchmark(dataset: EvalDataset, verbose: bool = False) -> DatasetMetrics:
    """Run benchmark with mock retrieval (no embeddings needed)."""
    dataset_metrics = DatasetMetrics(
        dataset_name=dataset.name,
        total_queries=len(dataset.queries)
    )
    
    typer.secho(f"\n📊 Mock Benchmark (No External Dependencies)", fg=typer.colors.CYAN, bold=True)
    typer.echo(f"Dataset: {dataset.name}")
    typer.echo(f"Queries: {len(dataset.queries)}")
    typer.echo(f"Chunks: {len(dataset.chunks)}\n")
    
    for eval_query in dataset.queries:
        # Simulate retrieval with timing
        with LatencyTimer() as timer:
            time.sleep(random.uniform(0.01, 0.1))  # Simulate latency
            
            # Mock retrieval: mostly correct chunks with occasional false positives
            expected_ids = eval_query.expected_chunk_ids
            all_chunk_ids = [ch.id for ch in dataset.chunks]
            
            # Retrieve expected chunks
            num_to_retrieve = min(5, len(expected_ids) + random.randint(0, 1))
            retrieved_ids = list(expected_ids)[:num_to_retrieve]
            
            # Add false positive ~30% of time
            if random.random() > 0.7 and len(retrieved_ids) < 5:
                false_positive = random.choice([
                    cid for cid in all_chunk_ids if cid not in expected_ids
                ])
                retrieved_ids.append(false_positive)
        
        # Compute metrics
        retrieval_metrics = compute_retrieval_metrics(
            retrieved_ids=retrieved_ids,
            expected_ids=expected_ids
        )
        
        query_metrics = QueryMetrics(
            query_id=eval_query.id,
            query_text=eval_query.text,
            retrieval=retrieval_metrics,
            latency_ms=timer.elapsed_ms,
            retrieved_count=len(retrieved_ids),
            expected_count=len(expected_ids),
            answer_length=sum(len(dataset.get_chunk(cid).text) for cid in retrieved_ids if dataset.get_chunk(cid)),
            retrieved_ids=retrieved_ids,
            expected_ids=expected_ids
        )
        
        dataset_metrics.add_query(query_metrics)
        
        if verbose:
            fg = typer.colors.GREEN if query_metrics.retrieval.f1 > 0.7 else (
                typer.colors.YELLOW if query_metrics.retrieval.f1 > 0.5 else typer.colors.RED
            )
            typer.secho(
                f"  [{query_metrics.query_id}] F1={query_metrics.retrieval.f1:.2f} "
                f"P={query_metrics.retrieval.precision:.2f} R={query_metrics.retrieval.recall:.2f}",
                fg=fg
            )
    
    # Print report
    report = EvaluationEngine.format_report(dataset_metrics)
    typer.echo(report)
    
    return dataset_metrics
