"""Dataset de evaluación para el sistema RAG Mentor-IA.

Este dataset está diseñado para evaluar el retrieval semántico real,
NO el léxico. Las queries intencionalmente usan vocabulario diferente al
del corpus indexado para detectar fallos de paráfrasis.

Uso:
    from app.evaluation.datasets_real import create_domain_eval_dataset

Cómo ampliar el dataset
-----------------------
1. Ejecuta una consulta real contra el sistema.
2. Inspecciona los chunks recuperados con `app.main ask --verbose`.
3. Si el resultado correcto fue recuperado, añade esa query como EvalQuery
   con los IDs de chunks devueltos como expected_chunk_ids.
4. Si el resultado fue incorrecto, añade la query con los IDs correctos
   para que el benchmark detecte la regresión.

Convenciones de ID
------------------
Los IDs deben coincidir con los IDs de chunks almacenados en Chroma.
Para obtenerlos usa:
    python -m app.main ask "tu pregunta" --verbose
y copia el campo "id" de los chunks del resultado.

IMPORTANTE: este dataset usa Jaccard fuzzy matching (threshold 0.65)
en el motor de evaluación, por lo que los IDs en expected_chunk_ids
pueden ser aproximados si el texto del chunk es suficientemente similar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Any

from app.evaluation.datasets import EvalDataset, EvalChunk, EvalQuery


# ---------------------------------------------------------------------------
# Queries de evaluación semántica real
# ---------------------------------------------------------------------------
# Cada grupo de queries cubre un tema pero con vocabulario intencionalmente
# variado para detectar dependencia léxica del sistema de retrieval.

def create_domain_eval_dataset() -> EvalDataset:
    """Dataset de evaluación semántica para el dominio de parque de atracciones.

    Las queries están escritas con paráfrasis deliberadas para medir si el
    sistema recupera por semántica (correcto) o por léxico (deficiente).

    expected_chunk_ids: inicialmente vacíos — deben completarse ejecutando
    el sistema real con `python -m app.main ask "<query>" --verbose` y
    copiando los IDs de los chunks correctos.

    Flujo de trabajo para completar el dataset:
    1. Indexar Notion: `python -m app.main index`
    2. Para cada query, ejecutar: `python -m app.main ask "<query>"`
    3. Anotar los chunk IDs correctos en expected_chunk_ids
    4. Ejecutar: `python -m app.main benchmark` (sin --dry-run)
    """
    chunks: List[EvalChunk] = []   # se pueblan desde Chroma en tiempo real

    queries: List[EvalQuery] = [
        # ── Bloque 1: Roles del sistema ────────────────────────────────
        # Variantes léxicas de "operario"
        EvalQuery(
            id="sem_q01",
            text="¿Qué responsabilidades tiene el operario?",
            expected_chunk_ids=[],  # completar con IDs reales post-indexación
            expected_answer="El operario controla el acceso a las atracciones, verifica requisitos de seguridad y atiende emergencias.",
        ),
        EvalQuery(
            id="sem_q02",
            text="Funciones del empleado encargado de las atracciones",  # paráfrasis
            expected_chunk_ids=[],
            expected_answer="El operario controla el acceso a las atracciones, verifica requisitos de seguridad y atiende emergencias.",
        ),
        EvalQuery(
            id="sem_q03",
            text="¿Qué hace el actor que supervisa la seguridad de los visitantes?",  # paráfrasis
            expected_chunk_ids=[],
            expected_answer="El operario verifica que los visitantes cumplan los requisitos de seguridad.",
        ),

        # ── Bloque 2: Arquitectura del sistema ─────────────────────────
        EvalQuery(
            id="sem_q04",
            text="¿Qué arquitectura utiliza el sistema?",
            expected_chunk_ids=[],
            expected_answer="",
        ),
        EvalQuery(
            id="sem_q05",
            text="¿Cómo está estructurado el software internamente?",  # paráfrasis
            expected_chunk_ids=[],
            expected_answer="",
        ),
        EvalQuery(
            id="sem_q06",
            text="Descripción técnica de los componentes del sistema",  # paráfrasis
            expected_chunk_ids=[],
            expected_answer="",
        ),

        # ── Bloque 3: Casos de uso ─────────────────────────────────────
        EvalQuery(
            id="sem_q07",
            text="¿Cuáles son los casos de uso del sistema?",
            expected_chunk_ids=[],
            expected_answer="",
        ),
        EvalQuery(
            id="sem_q08",
            text="¿Qué funcionalidades ofrece el sistema a sus usuarios?",  # paráfrasis
            expected_chunk_ids=[],
            expected_answer="",
        ),

        # ── Bloque 4: Requisitos ───────────────────────────────────────
        EvalQuery(
            id="sem_q09",
            text="¿Cuáles son los requisitos funcionales?",
            expected_chunk_ids=[],
            expected_answer="",
        ),
        EvalQuery(
            id="sem_q10",
            text="¿Qué debe ser capaz de hacer el sistema obligatoriamente?",  # paráfrasis
            expected_chunk_ids=[],
            expected_answer="",
        ),

        # ── Bloque 5: Mantenimiento / técnico ─────────────────────────
        EvalQuery(
            id="sem_q11",
            text="¿Quién realiza el mantenimiento de las atracciones?",
            expected_chunk_ids=[],
            expected_answer="",
        ),
        EvalQuery(
            id="sem_q12",
            text="¿Qué personal técnico se encarga de las reparaciones?",  # paráfrasis
            expected_chunk_ids=[],
            expected_answer="",
        ),
    ]

    return EvalDataset(
        name="mentor_ia_semantic_eval_v1",
        chunks=chunks,
        queries=queries,
    )


# ---------------------------------------------------------------------------
# Helper para poblar expected_chunk_ids desde el sistema real
# ---------------------------------------------------------------------------

def annotate_dataset_from_system(
    dataset: EvalDataset,
    query_service,
    top_k: int = 5,
) -> EvalDataset:
    """Ejecuta cada query del dataset contra el sistema real y guarda los IDs
    de los chunks recuperados como expected_chunk_ids.

    ATENCIÓN: esto genera el ground truth automáticamente. Debe revisarse
    manualmente para eliminar falsos positivos (chunks recuperados pero incorrectos).

    Args:
        dataset: Dataset con queries y expected_chunk_ids vacíos.
        query_service: QueryService ya construido con build_services().
        top_k: Número máximo de chunks a recuperar por query.

    Returns:
        Dataset con expected_chunk_ids poblados (requiere revisión manual).
    """
    from app.core.query import Query

    annotated_queries = []
    for eval_query in dataset.queries:
        query = Query(text=eval_query.text, filters={}, max_results=top_k)
        result = query_service.retrieve(query)
        chunk_ids = [c.id for c in (result.chunks or [])]
        annotated_queries.append(EvalQuery(
            id=eval_query.id,
            text=eval_query.text,
            expected_chunk_ids=chunk_ids,
            expected_answer=eval_query.expected_answer,
        ))

    return EvalDataset(
        name=dataset.name,
        chunks=dataset.chunks,
        queries=annotated_queries,
    )
