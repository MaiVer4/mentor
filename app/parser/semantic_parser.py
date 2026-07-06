from typing import List
from app.connectors.notion.models import NotionNode
from app.core.document import Document


class SemanticParser:
    """Reconstruye una jerarquía semántica a partir de la lista de bloques.

    En Notion los headings y los párrafos suelen ser hermanos; este parser
    mantiene una pila de headings (heading_1..heading_6) y asigna cada bloque
    al heading activo más cercano.
    """

    HEADING_PREFIX = "heading_"
    STRUCTURE_TYPES = {
        "child_page",
        "child_database",
    }

    def parse(self, nodes: List[NotionNode]) -> List[Document]:
        # Aplanar nodos en orden de lectura (pre-order)
        flat = list(self._flatten(nodes))

        documents: List[Document] = []
        stack: List[tuple[int, str]] = []  # (level, title)

        for node in flat:
            ntype = node.type or ""

            # Heading
            if ntype.startswith(self.HEADING_PREFIX):
                try:
                    level = int(ntype.split("_")[1])
                except Exception:
                    level = 1

                # Pop headings of same or deeper level
                while stack and stack[-1][0] >= level:
                    stack.pop()

                title = (node.text or f"{ntype}").strip()
                stack.append((level, title))

                path = " > ".join([t for _, t in stack])

                documents.append(Document(
                    id=node.id,
                    text=node.text or "",
                    path=path or "ROOT",
                    breadcrumbs=[t for _, t in stack],
                    source="notion",
                    metadata={"type": node.type, "depth": len(stack)},
                ))

            # child_page / child_database: tratar como bloque estructural de nivel 1
            elif ntype in self.STRUCTURE_TYPES:
                # reset to top-level
                while stack and stack[-1][0] >= 1:
                    stack.pop()

                title = (node.text or ntype).strip()
                stack.append((1, title))

                path = " > ".join([t for _, t in stack])

                documents.append(Document(
                    id=node.id,
                    text=node.text or "",
                    path=path or "ROOT",
                    breadcrumbs=[t for _, t in stack],
                    source="notion",
                    metadata={"type": node.type, "depth": len(stack)},
                ))

            else:
                # Otros bloques: asociarlos al heading actual
                path = " > ".join([t for _, t in stack])

                documents.append(Document(
                    id=node.id,
                    text=node.text or "",
                    path=path or "ROOT",
                    breadcrumbs=[t for _, t in stack],
                    source="notion",
                    metadata={"type": node.type, "depth": len(stack)},
                ))

        return documents

    def _flatten(self, nodes: List[NotionNode]):
        for node in nodes:
            yield node
            if node.children:
                for ch in self._flatten(node.children):
                    yield ch
