from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass(slots=True)
class Chunk:
    id: str
    document_id: str
    text: str
    path: str
    breadcrumbs: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
