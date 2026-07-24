from app.core.document import Document
from app.core.metadata import coerce_to_str, normalize_breadcrumbs

from app.config.domain_glossary import STRUCTURAL_TERMS, MODULES_MAP, VALID_ACTORS


class DocumentEnricher:

    def enrich(self, document: Document) -> Document:
        doc_type = document.metadata.get("type", "unknown")

        document.metadata["document_type"] = self._document_type(doc_type)
        document.metadata["source"] = document.source
        document.metadata["estimated_tokens"] = self._estimate_tokens(document.text)
        document.metadata["contains_code"] = self._contains_code(document)
        document.metadata["contains_table"] = self._contains_table(document)
        
        # Breadcrumbs y jerarquía
        breadcrumbs = normalize_breadcrumbs(document.breadcrumbs)
        valid_crumbs = [c for c in breadcrumbs if c.lower() not in STRUCTURAL_TERMS]
        
        document.metadata["documento"] = valid_crumbs[0] if len(valid_crumbs) > 0 else "unknown"
        document.metadata["capitulo"] = valid_crumbs[1] if len(valid_crumbs) > 1 else "unknown"
        document.metadata["seccion"] = valid_crumbs[2] if len(valid_crumbs) > 2 else "unknown"
        document.metadata["subseccion"] = valid_crumbs[3] if len(valid_crumbs) > 3 else "unknown"
        document.metadata["tema"] = valid_crumbs[-1] if valid_crumbs else "unknown"
        
        # Headings
        document.metadata["heading_principal"] = valid_crumbs[0] if len(valid_crumbs) > 0 else "unknown"
        document.metadata["heading_secundario"] = valid_crumbs[1] if len(valid_crumbs) > 1 else "unknown"

        # Overrides semánticos para secciones técnicas clave
        text_lower = (document.text or "").lower()
        first_crumb = valid_crumbs[0].lower() if valid_crumbs else ""

        if "configuración bd" in first_crumb or "configuracion bd" in first_crumb or "mcbd" in first_crumb or "base de datos relacional postgresql" in text_lower or "territorio_ninos_db" in text_lower or "configuración de hikaricp" in text_lower:
            document.metadata["seccion"] = "base de datos"
            document.metadata["tema"] = "base de datos"
            document.metadata["heading_principal"] = "base de datos"
            document.metadata["heading_secundario"] = "base de datos"
        elif "casos de uso" in first_crumb or "ecu" in first_crumb or "prototipado" in first_crumb or "caso de uso" in text_lower:
            document.metadata["seccion"] = "casos de uso"
            document.metadata["tema"] = "casos de uso"
            document.metadata["heading_principal"] = "casos de uso"
            document.metadata["heading_secundario"] = "casos de uso"
        elif "arquitectura" in first_crumb or "arquitectura del sistema" in text_lower or "patrón arquitectónico mvc" in text_lower or "frontend: aplicación de página" in text_lower:
            document.metadata["seccion"] = "arquitectura"
            document.metadata["capitulo"] = "arquitectura"
            document.metadata["tema"] = "arquitectura"
            document.metadata["heading_principal"] = "arquitectura"
            document.metadata["heading_secundario"] = "arquitectura"
        elif "pruebas" in first_crumb or "plan de pruebas" in first_crumb:
            document.metadata["seccion"] = "pruebas"
            document.metadata["tema"] = "pruebas"
            document.metadata["heading_principal"] = "pruebas"
            document.metadata["heading_secundario"] = "pruebas"

        # Ruta lógica
        document.metadata["ruta_logica"] = document.path or "ROOT"
        
        document.metadata["language"] = self._detect_language(document.text)
        document.metadata["heading_level"] = self._heading_level(doc_type)
        document.metadata["source_page"] = self._infer_source_page(document)
        
        # Inferencia de negocio
        document.metadata["module"] = self._infer_module(document)
        document.metadata["actor"] = self._infer_actor(document)
        document.metadata["artifact"] = self._infer_artifact(document)
        
        # Códigos de requisitos
        document.metadata["rf"] = self._infer_rf(document)
        document.metadata["rnf"] = self._infer_rnf(document)
        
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
        breadcrumbs = normalize_breadcrumbs(document.breadcrumbs)
        breadcrumbs_str = coerce_to_str(document.breadcrumbs)
        combined_text = f"{document.path} {breadcrumbs_str} {document.text}".lower()
        
        # Buscar coincidencias léxicas en el mapeo de módulos
        for canonical, keywords in MODULES_MAP.items():
            for kw in keywords:
                if kw in combined_text:
                    return canonical
                    
        # Fallback a primer breadcrumb que no sea estructural
        if breadcrumbs:
            valid_crumbs = [c.lower() for c in breadcrumbs if c.lower() not in STRUCTURAL_TERMS]
            if valid_crumbs:
                return valid_crumbs[0]
        if document.path and document.path != "ROOT":
            parts = [p.lower() for p in document.path.split(" > ") if p.lower() not in STRUCTURAL_TERMS]
            if parts:
                return parts[0]
        return "unknown"

    def _infer_actor(self, document: Document) -> str:
        actors_list = VALID_ACTORS
        breadcrumbs_str = coerce_to_str(document.breadcrumbs)
        text = f" {document.text} {breadcrumbs_str} ".lower()
        
        matched = []
        for actor in actors_list:
            if actor in text:
                matched.append(actor)
        if matched:
            return ",".join(sorted(matched))
            
        # Fallback a sección si no es un término estructural
        section = str(document.metadata.get("section", "unknown")).lower()
        if section not in STRUCTURAL_TERMS:
            return section
        return "unknown"

    def _infer_rf(self, document: Document) -> str:
        import re
        match = re.search(r"\b(rf[-_]?\d+)\b", document.text, re.IGNORECASE)
        if match:
            return match.group(1).upper()
        return "none"

    def _infer_rnf(self, document: Document) -> str:
        import re
        match = re.search(r"\b(rnf[-_]?\d+)\b", document.text, re.IGNORECASE)
        if match:
            return match.group(1).upper()
        return "none"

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
        if "no funcional" in lower_text or "rendimiento" in lower_text or "seguridad" in lower_text:
            return "No funcional"
        if "funcional" in lower_text:
            return "Funcional"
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

