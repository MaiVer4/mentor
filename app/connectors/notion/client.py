from typing import Optional


class NotionClientManager:
    def __init__(self, api_key: Optional[str] = None):
        if not api_key:
            raise ValueError("NOTION_API_KEY is required for Notion client initialization.")

        try:
            from notion_client import Client
        except ImportError as exc:
            raise ImportError(
                "notion-client is required for NotionLoader. Install it with `pip install notion-client`."
            ) from exc

        self.client = Client(auth=api_key)

    def get_client(self):
        return self.client
