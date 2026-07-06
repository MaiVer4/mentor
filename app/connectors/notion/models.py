from dataclasses import dataclass, field


@dataclass
class NotionNode:

    id: str

    type: str

    text: str

    has_children: bool

    children: list["NotionNode"] = field(default_factory=list)
