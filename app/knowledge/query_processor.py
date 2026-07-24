"""QueryProcessor: normalizes, expands, and structures queries using glossary and LLM."""

import re
import json
import logging
from typing import Dict, List, Set, Tuple, Any

from app.config.settings import Settings
from app.core.interfaces.llm_client import BaseLLMClient
from app.knowledge.llm_client import LLMClient
from app.config.domain_glossary import DOMAIN_SYNONYMS

logger = logging.getLogger(__name__)


class QueryProcessor:
    def __init__(
        self,
        settings: Settings | None = None,
        glossary: List[Dict[str, Any]] | None = None,
        llm: BaseLLMClient | None = None,
    ):
        self.settings = settings or Settings()
        self.glossary = glossary or DOMAIN_SYNONYMS
        self.llm = llm or LLMClient(self.settings)

    def clean_text(self, text: str) -> str:
        """Applies basic normalization: lowercasing, stripping, punctuation removal."""
        text = (text or "").lower().strip()
        text = re.sub(r"[^\w\sáéíóúüñ]", "", text)
        return text

    def expand_query(self, query_text: str) -> str:
        """Expands the query text using the multi-word bidirectional domain glossary."""
        cleaned = self.clean_text(query_text)
        new_terms: Set[str] = set()

        for group in self.glossary:
            canonical = group["canonical"]
            synonyms = group["synonyms"]

            # Check if query contains any of the synonyms or the canonical name
            matched = False
            for syn in synonyms:
                # Use word boundaries or clean substring matches
                pattern = r"\b" + re.escape(syn) + r"\b"
                if re.search(pattern, cleaned):
                    matched = True
                    break

            if matched:
                # Add all synonyms from this group (excluding terms already in query)
                query_words = set(cleaned.split())
                for syn in synonyms:
                    # Only add simple words to avoid cluttering query string with long phrases
                    for word in syn.split():
                        if word not in query_words:
                            new_terms.add(word)
                new_terms.add(canonical)

        if new_terms:
            sorted_terms = sorted(list(new_terms))
            return f"{query_text} ({' '.join(sorted_terms)})"
        return query_text


    # ------------------------------------------------------------------
    # Phase 3: Adaptive Retrieval Methods
    # ------------------------------------------------------------------

    def generate_multi_queries(self, query_text: str) -> List[str]:
        """Uses LLM to generate alternative phrasing of the query to expand retrieval coverage."""
        system_prompt = (
            "Genera 2 versiones alternativas y cortas en español de la siguiente pregunta "
            "para buscar en un sistema de base de datos vectorial de documentación técnica. "
            "Devuelve una línea por versión, sin enumerar, sin texto adicional."
        )
        response = self.llm.ask(system_prompt, f"Pregunta: {query_text}")
        if not response:
            return []

        alternatives = []
        for line in response.splitlines():
            line = line.strip().strip("-*•").strip()
            # Clean leading numbers like "1. ", "1) ", "2.- "
            line = re.sub(r"^\d+[\.\)]\s*", "", line).strip()
            if line and len(line) > 5:
                alternatives.append(line)
        return alternatives[:2]


    def generate_hyde_document(self, query_text: str) -> str:
        """Generates a hypothetical technical document response to use for dense vector lookup."""
        system_prompt = (
            "Eres un asistente de documentación técnica. "
            "Genera un párrafo hipotético corto en español que responda la pregunta del usuario. "
            "Pautas obligatorias:\n"
            "1. Usa ÚNICAMENTE los términos y conceptos presentes en la pregunta.\n"
            "2. NO inventes nombres de tecnologías, frameworks, bases de datos o proveedores cloud (por ejemplo, NO menciones AWS, Kubernetes, React, Docker, microservicios, etc.) a menos que se mencionen explícitamente en la consulta.\n"
            "3. Mantén un tono neutro y puramente descriptivo.\n"
            "4. Escribe directamente la respuesta hipotética, sin introducciones ni comentarios."
        )
        response = self.llm.ask(system_prompt, f"Pregunta: {query_text}")
        return (response or "").strip()

    def extract_self_query(self, query_text: str) -> Tuple[str, Dict[str, Any]]:
        """Parses the query text to extract metadata filters (e.g. actor, module) using LLM and local glossary heuristics.

        Returns:
            (refined_query, filters)
        """
        system_prompt = (
            "Analiza la siguiente consulta y extrae filtros de metadatos "
            "si se mencionan de forma explícita o implícita en ella.\n"
            "Los metadatos válidos son:\n"
            "- actor: ['operario', 'taquillero', 'administrador', 'desarrollador', 'analista', 'cliente', 'tester', 'product owner']\n"
            "- module: ['m01', 'm02', 'm03', 'm04', 'm05']\n"
            "- seccion: ['arquitectura', 'casos de uso', 'roles', 'tecnologías', 'base de datos', 'requisitos']\n"
            "- documento: ['territorio de niños', 'manual de usuario', 'especificación de requisitos']\n"
            "- rf: código de requisito funcional (ej. 'RF22', 'RF23')\n"
            "- rnf: código de requisito no funcional (ej. 'RNF1')\n\n"
            "Devuelve ÚNICAMENTE un objeto JSON válido con la siguiente estructura:\n"
            "{\n  \"query\": \"pregunta refinada sin los nombres de filtros extraídos\",\n"
            "  \"filters\": {\"metadata_key\": \"valor\"}\n"
            "}\n"
            "Si no encuentras filtros válidos, devuelve 'filters' vacío. "
            "No respondas con texto fuera del JSON."
        )

        filters = {}
        refined_query = query_text

        response = self.llm.ask(system_prompt, f"Consulta: {query_text}")
        if response:
            try:
                cleaned_json = response.strip()
                if cleaned_json.startswith("```json"):
                    cleaned_json = cleaned_json[7:]
                if cleaned_json.endswith("```"):
                    cleaned_json = cleaned_json[:-3]
                cleaned_json = cleaned_json.strip()

                data = json.loads(cleaned_json)
                refined_query = data.get("query", query_text)
                filters = data.get("filters", {})
            except Exception as exc:
                logger.debug("Failed to parse Self-Query response: %s", exc)

        # Local glossary heuristics override to guarantee robust filters for actors/modules
        cleaned_text = self.clean_text(query_text)
        for group in self.glossary:
            canonical = group["canonical"]
            synonyms = group["synonyms"]

            # Check if query contains any of the synonyms
            matched = False
            for syn in synonyms:
                pattern = r"\b" + re.escape(syn) + r"\b"
                if re.search(pattern, cleaned_text):
                    matched = True
                    break

            if matched:
                if canonical in {"operario", "administrador", "taquillero"}:
                    filters["actor"] = canonical


        sanitized_filters = {str(k): str(v) for k, v in filters.items() if v}
        return refined_query, sanitized_filters

