"""Benchmark runner para el sistema RAG Mentor-IA.

Modos de ejecución
------------------
1. **Real** (default): ejecuta el pipeline completo (Chroma + embeddings real).
   Requiere credenciales configuradas y que el índice esté populado.

2. **Mock** (--dry-run): usa datos sintéticos y un retriever simulado.
   Solo sirve para comprobar que la infraestructura de métricas funciona —
   NO mide la calidad real del sistema.

Por qué el modo real es el default
-----------------------------------
El modo mock siempre devuelve los IDs correctos directamente desde el
ground truth (sin hacer retrieval), lo que produce P=1.00, R=1.00 de
forma trivial. Esas métricas no indican nada sobre el comportamiento
del sistema en producción. El modo real mide el sistema tal como lo
experimenta el usuario.
"""

import json
import time
import random
from pathlib import Path
from typing import Optional

import typer

from app.evaluation.datasets import create_theme_park_dataset, EvalDataset
from app.evaluation.evaluator import EvaluationEngine
from app.evaluation.metrics import (
    DatasetMetrics, QueryMetrics, compute_retrieval_metrics, LatencyTimer
)
from app.config.settings import Settings


def build_query_service(settings: Settings):
    """Construye QueryService usando los servicios reales de la aplicación."""
    from app.services.factory import build_services
    services = build_services(settings)
    return services.query_service


def run_benchmark(
    settings: Settings,
    output_path: Optional[str] = None,
    use_mock: bool = False,
    verbose: bool = False,
) -> dict:
    """Ejecuta el benchmark con datos reales o simulados.

    Args:
        settings:     Configuración de la aplicación.
        output_path:  Ruta opcional donde guardar el reporte JSON.
        use_mock:     Si True usa datos sintéticos (sin embeddings).
                      Por defecto False — se ejecuta el pipeline real.
        verbose:      Si True imprime detalles de cada consulta.

    Returns:
        Diccionario con 'summary', 'details' y 'report_path'.
    """
    dataset = create_theme_park_dataset()

    if use_mock:
        dataset_metrics = _run_mock_benchmark(dataset, verbose)
    else:
        dataset_metrics = _run_real_benchmark(settings, dataset, verbose)

    report_path = output_path or str(Path(settings.evaluation_report_path))
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(dataset_metrics.to_dict(), f, ensure_ascii=False, indent=2)

    return {
        "summary": {
            "precision": dataset_metrics.avg_precision,
            "recall": dataset_metrics.avg_recall,
            "f1": dataset_metrics.avg_f1,
            "mrr": dataset_metrics.avg_mrr,
            "ndcg": dataset_metrics.avg_ndcg,
            "hit_rate": dataset_metrics.avg_hit_rate,
            "latency_ms": dataset_metrics.avg_latency_ms,
            "total_queries": len(dataset_metrics.queries),
        },
        "details": dataset_metrics.to_dict(),
        "report_path": report_path,
    }


# ---------------------------------------------------------------------------
# Real benchmark (executes the full RAG pipeline)
# ---------------------------------------------------------------------------

def _run_real_benchmark(
    settings: Settings,
    dataset: EvalDataset,
    verbose: bool = False,
) -> DatasetMetrics:
    """Ejecuta el pipeline RAG real y mide P, R, F1, MRR, NDCG, Hit Rate.

    Usa Jaccard fuzzy matching (threshold 0.65) para emparejar chunks
    recuperados con el ground truth. Threshold más alto que el anterior
    (0.5) para reducir falsos positivos en el matching.
    """
    typer.secho("\n📊 Real Benchmark (Pipeline Completo)", fg=typer.colors.CYAN, bold=True)
    typer.echo(f"Dataset: {dataset.name}")
    typer.echo(f"Queries: {len(dataset.queries)}")

    try:
        query_service = build_query_service(settings)
    except Exception as exc:
        typer.secho(
            f"✘ No se pudo construir QueryService: {exc}\n"
            "  Verifica que NOTION_API_KEY, NOTION_PAGE_ID y el proveedor de "
            "embeddings estén configurados en .env\n"
            "  Usa --dry-run para ejecutar el benchmark sin dependencias externas.",
            fg=typer.colors.RED,
        )
        raise

    # Usar threshold 0.65 (más estricto que el anterior 0.5)
    evaluator = EvaluationEngine(dataset, query_service, jaccard_threshold=0.65)
    dataset_metrics = evaluator.evaluate_dataset()

    if verbose:
        for q in dataset_metrics.queries:
            fg = (
                typer.colors.GREEN if q.retrieval.f1 > 0.7 else
                typer.colors.YELLOW if q.retrieval.f1 > 0.4 else
                typer.colors.RED
            )
            typer.secho(
                f"  [{q.query_id}] F1={q.retrieval.f1:.2f} "
                f"P={q.retrieval.precision:.2f} R={q.retrieval.recall:.2f} "
                f"MRR={q.retrieval.mrr:.2f}  — {q.query_text[:55]}",
                fg=fg,
            )

    report = EvaluationEngine.format_report(dataset_metrics)
    typer.echo(report)
    return dataset_metrics


# ---------------------------------------------------------------------------
# Mock benchmark (synthetic data — for infrastructure testing only)
# ---------------------------------------------------------------------------

def _run_mock_benchmark(dataset: EvalDataset, verbose: bool = False) -> DatasetMetrics:
    """Benchmark sintético SIN retrieval real.

    ADVERTENCIA: este modo devuelve los IDs correctos directamente desde el
    ground truth. Produce P≈1.00, R≈1.00 de forma trivial. NO representa
    la calidad del sistema en producción — solo verifica que la infraestructura
    de métricas funciona correctamente.
    """
    typer.secho(
        "\n⚠️  Mock Benchmark (sin retrieval real — solo verifica infraestructura de métricas)",
        fg=typer.colors.YELLOW,
        bold=True,
    )
    typer.echo(f"Dataset: {dataset.name}")
    typer.echo(f"Queries: {len(dataset.queries)}\n")

    dataset_metrics = DatasetMetrics(
        dataset_name=dataset.name,
        total_queries=len(dataset.queries),
    )

    for eval_query in dataset.queries:
        with LatencyTimer() as timer:
            time.sleep(random.uniform(0.01, 0.1))  # latencia simulada

            expected_ids = eval_query.expected_chunk_ids
            all_chunk_ids = [ch.id for ch in dataset.chunks]

            num_to_retrieve = min(5, len(expected_ids) + random.randint(0, 1))
            retrieved_ids = list(expected_ids)[:num_to_retrieve]

            # Falso positivo ~30% de las veces
            if random.random() > 0.7 and len(retrieved_ids) < 5:
                false_positive = random.choice(
                    [cid for cid in all_chunk_ids if cid not in expected_ids]
                )
                retrieved_ids.append(false_positive)

        retrieval_metrics = compute_retrieval_metrics(
            retrieved_ids=retrieved_ids,
            expected_ids=expected_ids,
        )

        query_metrics = QueryMetrics(
            query_id=eval_query.id,
            query_text=eval_query.text,
            retrieval=retrieval_metrics,
            latency_ms=timer.elapsed_ms,
            retrieved_count=len(retrieved_ids),
            expected_count=len(expected_ids),
            answer_length=sum(
                len(dataset.get_chunk(cid).text)
                for cid in retrieved_ids
                if dataset.get_chunk(cid)
            ),
            retrieved_ids=retrieved_ids,
            expected_ids=expected_ids,
        )

        dataset_metrics.add_query(query_metrics)

        if verbose:
            fg = (
                typer.colors.GREEN if query_metrics.retrieval.f1 > 0.7 else
                typer.colors.YELLOW if query_metrics.retrieval.f1 > 0.5 else
                typer.colors.RED
            )
            typer.secho(
                f"  [{query_metrics.query_id}] F1={query_metrics.retrieval.f1:.2f} "
                f"P={query_metrics.retrieval.precision:.2f} R={query_metrics.retrieval.recall:.2f}",
                fg=fg,
            )

    report = EvaluationEngine.format_report(dataset_metrics)
    typer.echo(report)
    return dataset_metrics
