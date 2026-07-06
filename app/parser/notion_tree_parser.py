from typing import List, Dict
from app.connectors.notion.models import NotionNode


class NotionTreeParser:

    STRUCTURE_TYPES = {
        "heading_1",
        "heading_2",
        "heading_3",
        "heading_4",
        "child_page",
        "child_database",
    }

    def parse(self, nodes: List[NotionNode]) -> List[Dict]:
        documents = []

        for node in nodes:
            documents.extend(self._walk(node, path=[], depth=0))

        return documents

    def _walk(self, node: NotionNode, path: List[str], depth: int):

        documents = []

        # SOLO estructura real, NO texto
        new_path = list(path)

        if node.type in self.STRUCTURE_TYPES and node.text:
            new_path.append(node.text.strip())

        # Documento
        if node.text and node.text.strip():

            documents.append({
                "node_id": node.id,
                "type": node.type,
                "text": node.text.strip(),

                "path": " > ".join(new_path) if new_path else "ROOT",

                "breadcrumbs": new_path.copy(),

                "depth": depth,
            })

        # hijos
        for child in node.children:
            documents.extend(
                self._walk(child, new_path, depth + 1)
            )

        return documents

