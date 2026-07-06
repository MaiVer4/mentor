from .client import NotionClientManager
from typing import Optional


class NotionLoader:

    def __init__(self, notion_api_key: Optional[str] = None):
        self.client = NotionClientManager(api_key=notion_api_key).get_client()

    def _get_children(self, block_id):
        """
        Obtiene todos los hijos de un bloque de forma recursiva.
        """

        children = []
        cursor = None

        while True:

            response = self.client.blocks.children.list(
                block_id=block_id,
                start_cursor=cursor,
                page_size=100
            )

            for block in response["results"]:

                node = {
                    "id": block["id"],
                    "type": block["type"],
                    "has_children": block["has_children"],
                    "block": block,
                    "children": []
                }

                if block["has_children"]:
                    node["children"] = self._get_children(block["id"])

                children.append(node)

            if not response["has_more"]:
                break

            cursor = response["next_cursor"]

        return children

    def load_page(self, page_id):
        """
        Carga completamente una página de Notion
        devolviendo un árbol de bloques.
        """
        return self._get_children(page_id)