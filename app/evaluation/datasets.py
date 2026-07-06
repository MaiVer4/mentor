"""Mock datasets for evaluation without external dependencies."""

from dataclasses import dataclass, field
from typing import List, Dict, Any
import json
from pathlib import Path


@dataclass
class EvalChunk:
    """A text chunk with metadata."""
    id: str
    text: str
    path: str  # document path
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalQuery:
    """An evaluation query with expected relevant chunks."""
    id: str
    text: str
    expected_chunk_ids: List[str]  # ground truth: which chunks should be retrieved
    expected_answer: str  # expected LLM response (for quality eval)


@dataclass
class EvalDataset:
    """Complete evaluation dataset."""
    name: str
    chunks: List[EvalChunk]
    queries: List[EvalQuery]
    
    def get_chunk(self, chunk_id: str) -> EvalChunk | None:
        for chunk in self.chunks:
            if chunk.id == chunk_id:
                return chunk
        return None


def create_theme_park_dataset() -> EvalDataset:
    """Create a mock dataset about theme park roles.
    
    This mirrors the Notion content about park staff responsibilities.
    """
    chunks = [
        # Operario
        EvalChunk(
            id="chunk_01",
            text="El operario es responsable de controlar el acceso a las atracciones. Verifica que los visitantes cumplan los requisitos de seguridad (altura mínima, condición física).",
            path="Roles/Operario",
            metadata={"role": "operario", "domain": "access_control"}
        ),
        EvalChunk(
            id="chunk_02",
            text="El operario debe asegurar que los equipos de seguridad estén en buen estado. Realiza inspecciones diarias de arneses, cinturones y sistemas de frenado.",
            path="Roles/Operario",
            metadata={"role": "operario", "domain": "safety_equipment"}
        ),
        EvalChunk(
            id="chunk_03",
            text="El operario atiende emergencias en las atracciones. Debe estar capacitado en primeros auxilios y procedimientos de evacuación de emergencia.",
            path="Roles/Operario",
            metadata={"role": "operario", "domain": "emergency_response"}
        ),
        
        # Administrador
        EvalChunk(
            id="chunk_04",
            text="El administrador gestiona usuarios y configuración del parque. Controla permisos de acceso al sistema y mantiene la base de datos de empleados actualizada.",
            path="Roles/Administrador",
            metadata={"role": "administrador", "domain": "system_admin"}
        ),
        EvalChunk(
            id="chunk_05",
            text="El administrador supervisa reportes de seguridad y mantenimiento. Analiza incidentes y propone mejoras en procesos.",
            path="Roles/Administrador",
            metadata={"role": "administrador", "domain": "oversight"}
        ),
        
        # Taquillero
        EvalChunk(
            id="chunk_06",
            text="El taquillero emite boletas en el punto de venta. Registra transacciones, maneja efectivo y sistemas de pago digital.",
            path="Roles/Taquillero",
            metadata={"role": "taquillero", "domain": "ticketing"}
        ),
        EvalChunk(
            id="chunk_07",
            text="El taquillero asiste a visitantes con información sobre atracciones, horarios y políticas de acceso. Proporciona recomendaciones personalizadas.",
            path="Roles/Taquillero",
            metadata={"role": "taquillero", "domain": "visitor_service"}
        ),
        
        # Mantenimiento
        EvalChunk(
            id="chunk_08",
            text="El técnico de mantenimiento realiza reparaciones y mantenimiento preventivo de atracciones. Identifica fallas y programa servicios técnicos.",
            path="Roles/Mantenimiento",
            metadata={"role": "maintenance", "domain": "repairs"}
        ),
    ]
    
    queries = [
        EvalQuery(
            id="query_01",
            text="¿Qué responsabilidades tiene el operario?",
            expected_chunk_ids=["chunk_01", "chunk_02", "chunk_03"],
            expected_answer="El operario es responsable de controlar el acceso a las atracciones, verificar requisitos de seguridad, inspeccionar equipos diariamente y atender emergencias."
        ),
        EvalQuery(
            id="query_02",
            text="¿Cuál es el rol del administrador?",
            expected_chunk_ids=["chunk_04", "chunk_05"],
            expected_answer="El administrador gestiona usuarios, configuración del sistema, supervisa reportes de seguridad y propone mejoras en procesos."
        ),
        EvalQuery(
            id="query_03",
            text="¿Qué hace el taquillero?",
            expected_chunk_ids=["chunk_06", "chunk_07"],
            expected_answer="El taquillero emite boletas, registra transacciones, maneja pagos y asiste a visitantes con información sobre atracciones."
        ),
        EvalQuery(
            id="query_04",
            text="¿Cómo se verifica la seguridad?",
            expected_chunk_ids=["chunk_02", "chunk_08"],
            expected_answer="La seguridad se verifica mediante inspecciones diarias de equipos, mantenimiento preventivo y cumplimiento de requisitos de acceso."
        ),
        EvalQuery(
            id="query_05",
            text="¿Quién maneja dinero en el parque?",
            expected_chunk_ids=["chunk_06"],
            expected_answer="El taquillero maneja el dinero en el punto de venta, registrando transacciones y procesando pagos."
        ),
    ]
    
    return EvalDataset(
        name="theme_park_roles",
        chunks=chunks,
        queries=queries
    )


def load_dataset_from_json(path: str) -> EvalDataset:
    """Load evaluation dataset from JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    chunks = [
        EvalChunk(
            id=ch["id"],
            text=ch["text"],
            path=ch["path"],
            metadata=ch.get("metadata", {})
        )
        for ch in data.get("chunks", [])
    ]
    
    queries = [
        EvalQuery(
            id=q["id"],
            text=q["text"],
            expected_chunk_ids=q.get("expected_chunk_ids", []),
            expected_answer=q.get("expected_answer", "")
        )
        for q in data.get("queries", [])
    ]
    
    return EvalDataset(
        name=data.get("name", "unknown"),
        chunks=chunks,
        queries=queries
    )


def save_dataset_to_json(dataset: EvalDataset, path: str) -> None:
    """Save evaluation dataset to JSON file."""
    data = {
        "name": dataset.name,
        "chunks": [
            {
                "id": ch.id,
                "text": ch.text,
                "path": ch.path,
                "metadata": ch.metadata
            }
            for ch in dataset.chunks
        ],
        "queries": [
            {
                "id": q.id,
                "text": q.text,
                "expected_chunk_ids": q.expected_chunk_ids,
                "expected_answer": q.expected_answer
            }
            for q in dataset.queries
        ]
    }
    
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
