"""Extractor inteligente de texto desde bloques de Notion.

Extrae `plain_text` desde cualquier estructura donde aparezca
`rich_text`, `title`, `caption`, etc.
"""

class RichTextExtractor:
    @staticmethod
    def extract(block: dict) -> str:
        # Intento directo: si existe la clave del tipo, buscar rich_text/title/caption
        btype = block.get("type")
        if btype and isinstance(block.get(btype), dict):
            candidate = block[btype]
            # Si el título o texto es directamente un string (como en child_page de Notion API)
            for key in ("title", "text"):
                if key in candidate and isinstance(candidate[key], str):
                    return candidate[key]
            # Si es una lista de objetos rich text
            for key in ("rich_text", "title", "caption", "text"):
                if key in candidate and isinstance(candidate[key], list):
                    return "".join([rt.get("plain_text", "") for rt in candidate[key]])

        # Búsqueda recursiva de cualquier `plain_text` en la estructura
        def find_plain_texts(obj):
            texts = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k == "plain_text" and isinstance(v, str):
                        texts.append(v)
                    else:
                        texts.extend(find_plain_texts(v))
            elif isinstance(obj, list):
                for item in obj:
                    texts.extend(find_plain_texts(item))
            return texts

        parts = find_plain_texts(block)
        return "".join(parts)
