from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass(slots=True)
class Query:
    text: str
    filters: Dict[str, Any] = field(default_factory=dict)
    max_results: int = 5

    def normalized_text(self) -> str:
        return self.text.strip()
