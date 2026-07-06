from dataclasses import dataclass, field
from typing import List, Dict, Any
from app.core.query import Query
from app.core.chunk import Chunk


@dataclass(slots=True)
class RetrievalResult:
    query: Query
    chunks: List[Chunk]
    total_candidates: int
    elapsed_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)
