from .client import NotionClientManager
from .models import NotionNode
from .extractor import RichTextExtractor
from typing import Optional


class NotionLoader:
    def __init__(self, notion_api_key: Optional[str] = None):
        self.client = NotionClientManager(api_key=notion_api_key).get_client()

    def _get_children(self, block_id):
        children = []
        cursor = None

        while True:
            response = self.client.blocks.children.list(
                block_id=block_id,
                start_cursor=cursor,
                page_size=100
            )

            for block in response.get("results", []):
                node_id = block.get("id")
                node_type = block.get("type")
                has_children = block.get("has_children", False)

                text = RichTextExtractor.extract(block)

                node_children = []
                if has_children:
                    node_children = self._get_children(block.get("id"))

                node = NotionNode(
                    id=node_id,
                    type=node_type,
                    text=text,
                    has_children=has_children,
                    children=node_children,
                )

                children.append(node)

            if not response.get("has_more"):
                break

            cursor = response.get("next_cursor")

        return children

    def load_page(self, page_id):
        return self._get_children(page_id)
