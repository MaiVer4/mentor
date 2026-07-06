from dataclasses import dataclass, field
from typing import List, Dict, Any
from app.core.retrieval_result import RetrievalResult


@dataclass(slots=True)
class MemorySession:
    session_id: str
    history: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_interaction(self, query: str, retrieval_result: RetrievalResult, prompt: str) -> None:
        self.history.append(
            {
                "query": query,
                "retrieved_chunks": [chunk.id for chunk in retrieval_result.chunks],
                "prompt": prompt,
                "metadata": retrieval_result.metadata,
            }
        )
