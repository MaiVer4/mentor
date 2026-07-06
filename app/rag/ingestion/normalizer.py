import re
from app.core.document import Document


class DocumentNormalizer:

    def normalize(self, document: Document) -> Document:
        normalized_text = self._normalize_text(document.text)
        normalized_path = self._normalize_path(document.path)
        normalized_breadcrumbs = [self._normalize_text(item) for item in document.breadcrumbs if item]

        document.text = normalized_text
        document.path = normalized_path
        document.breadcrumbs = normalized_breadcrumbs or (["ROOT"] if normalized_path == "ROOT" else [])

        document.metadata["normalized"] = True
        return document

    def _normalize_text(self, text: str) -> str:
        if text is None:
            return ""

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{2,}", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    def _normalize_path(self, path: str) -> str:
        if not path:
            return "ROOT"

        parts = [self._normalize_text(part) for part in path.split(" > ") if self._normalize_text(part)]
        return " > ".join(parts) if parts else "ROOT"
