from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass(slots=True)
class Document:
    id: str
    text: str
    path: str
    breadcrumbs: List[str]
    source: str = "notion"
    metadata: Dict[str, Any] = field(default_factory=dict)
