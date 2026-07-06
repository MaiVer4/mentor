from app.core.document import Document


class DocumentEnricher:

    def enrich(self, document: Document) -> Document:
        doc_type = document.metadata.get("type", "unknown")

        document.metadata["document_type"] = self._document_type(doc_type)
        document.metadata["source"] = document.source
        document.metadata["estimated_tokens"] = self._estimate_tokens(document.text)
        document.metadata["contains_code"] = self._contains_code(document)
        document.metadata["contains_table"] = self._contains_table(document)
        document.metadata["section"] = document.breadcrumbs[0] if document.breadcrumbs else "ROOT"
        document.metadata["language"] = self._detect_language(document.text)
        document.metadata["heading_level"] = self._heading_level(doc_type)
        document.metadata["source_page"] = self._infer_source_page(document)
        document.metadata["module"] = self._infer_module(document)
        document.metadata["actor"] = self._infer_actor(document)
        document.metadata["artifact"] = self._infer_artifact(document)
        document.metadata["requirement_type"] = self._infer_requirement_type(document)
        document.metadata["scrum_phase"] = self._infer_scrum_phase(document)
        document.metadata["priority"] = self._infer_priority(document)

        return document

    def _document_type(self, doc_type: str) -> str:
        if doc_type.startswith("heading_"):
            return "heading"
        if doc_type in {"bulleted_list_item", "numbered_list_item"}:
            return "list_item"
        if doc_type in {"table", "table_row"}:
            return "table"
        if doc_type in {"child_page", "child_database"}:
            return "section"
        if doc_type in {"quote", "callout", "code"}:
            return doc_type
        return "paragraph"

    def _estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        return max(1, len(text.split()))

    def _contains_code(self, document: Document) -> bool:
        return document.metadata.get("type") == "code" or "```" in document.text

    def _contains_table(self, document: Document) -> bool:
        return document.metadata.get("type") in {"table", "table_row"}

    def _detect_language(self, text: str) -> str:
        if not text:
            return "unknown"
        spanish_markers = [" el ", " la ", " de ", " para ", " con ", " que "]
        lower = f" {text.lower()} "
        return "es" if any(marker in lower for marker in spanish_markers) else "en"

    def _heading_level(self, doc_type: str) -> int | None:
        if doc_type.startswith("heading_"):
            try:
                return int(doc_type.split("_")[1])
            except ValueError:
                return None
        return None

    def _infer_source_page(self, document: Document) -> str:
        if document.path and document.path != "ROOT":
            return document.path.split(" > ")[0]
        return document.source

    def _infer_module(self, document: Document) -> str:
        if document.breadcrumbs:
            return document.breadcrumbs[0]
        if document.path and document.path != "ROOT":
            return document.path.split(" > ")[0]
        return "unknown"

    def _infer_actor(self, document: Document) -> str:
        actors = ["Operario", "Desarrollador", "Analista", "Cliente", "Tester", "Product Owner"]
        text = f" {document.text} {' '.join(document.breadcrumbs)} ".lower()
        for actor in actors:
            if actor.lower() in text:
                return actor
        return document.metadata.get("section", "unknown")

    def _infer_artifact(self, document: Document) -> str:
        lower_text = document.text.lower()
        if "rf-" in lower_text or "requisito" in lower_text:
            return "Requisito"
        if "caso de uso" in lower_text or "user story" in lower_text:
            return "Historia de usuario"
        if "diagrama" in lower_text or "arquitectura" in lower_text:
            return "Documento técnico"
        return "Documento"

    def _infer_requirement_type(self, document: Document) -> str:
        lower_text = document.text.lower()
        if "funcional" in lower_text:
            return "Funcional"
        if "no funcional" in lower_text or "rendimiento" in lower_text or "seguridad" in lower_text:
            return "No funcional"
        return "General"

    def _infer_scrum_phase(self, document: Document) -> str:
        lower_text = document.text.lower()
        if "sprint" in lower_text:
            return "Sprint"
        if "backlog" in lower_text:
            return "Backlog"
        if "review" in lower_text or "retro" in lower_text:
            return "Review"
        return "Discovery"

    def _infer_priority(self, document: Document) -> str:
        lower_text = document.text.lower()
        if "alta prioridad" in lower_text or "prioridad alta" in lower_text or "urgente" in lower_text:
            return "Alta"
        if "media prioridad" in lower_text or "prioridad media" in lower_text:
            return "Media"
        if "baja prioridad" in lower_text or "prioridad baja" in lower_text:
            return "Baja"
        return "Normal"
