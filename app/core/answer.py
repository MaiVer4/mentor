from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass(slots=True)
class Answer:
    prompt: str
    response_text: str | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)
