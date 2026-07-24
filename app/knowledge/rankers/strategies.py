from abc import ABC, abstractmethod
from typing import Any
import re
from app.core.chunk import Chunk
from app.core.query import Query
from app.core.metadata import coerce_to_str, tokenize_metadata
from app.knowledge.intent import QueryIntentClassifier, QueryIntent
from app.config.domain_glossary import STOPWORDS, NOISE_TERMS, DOMAIN_TERMS


class ScoringStrategy(ABC):
    @abstractmethod
    def score(self, chunk: Chunk, query: Query, weights: Any) -> float:
        """Compute scoring bonus or penalty for a chunk given a query and weights."""
        pass


class FieldBonusStrategy(ScoringStrategy):
    """Calculates exact and partial match bonuses for dedicated and generic metadata fields."""

    DEDICATED_FIELDS = frozenset({
        "section", "actor", "module", "scrum_phase",
        "documento", "capitulo", "seccion", "subseccion",
        "tema", "rf", "rnf", "prioridad",
        "heading_principal", "heading_secundario", "ruta_logica"
    })

    def score(self, chunk: Chunk, query: Query, weights: Any) -> float:
        score = 0.0
        # Dedicated field bonuses
        score += self._field_bonus(chunk, query, "section",            weights.section, weights.partial_multiplier)
        score += self._field_bonus(chunk, query, "actor",              weights.actor, weights.partial_multiplier)
        score += self._field_bonus(chunk, query, "module",             weights.module, weights.partial_multiplier)
        score += self._field_bonus(chunk, query, "scrum_phase",        weights.scrum_phase, weights.partial_multiplier)

        score += self._field_bonus(chunk, query, "documento",          weights.section, weights.partial_multiplier)
        score += self._field_bonus(chunk, query, "capitulo",           weights.section, weights.partial_multiplier)
        score += self._field_bonus(chunk, query, "seccion",            weights.section, weights.partial_multiplier)
        score += self._field_bonus(chunk, query, "subseccion",         weights.section, weights.partial_multiplier)
        score += self._field_bonus(chunk, query, "tema",               weights.section, weights.partial_multiplier)
        score += self._field_bonus(chunk, query, "rf",                 35.0, weights.partial_multiplier)
        score += self._field_bonus(chunk, query, "rnf",                35.0, weights.partial_multiplier)
        score += self._field_bonus(chunk, query, "heading_principal",  15.0, weights.partial_multiplier)
        score += self._field_bonus(chunk, query, "heading_secundario", 15.0, weights.partial_multiplier)

        # Generic filters
        for key, value in query.filters.items():
            if key in self.DEDICATED_FIELDS or (not value and value != 0):
                continue
            score += self._field_bonus(chunk, query, key, weights.generic, weights.partial_multiplier)

        return score

    def _field_bonus(self, chunk: Chunk, query: Query, field: str, weight: float, partial_multiplier: float) -> float:
        filter_val = query.filters.get(field)
        if not filter_val and filter_val != 0:
            return 0.0

        chunk_val = chunk.metadata.get(field)
        if chunk_val is None:
            return 0.0

        filter_str = coerce_to_str(filter_val)
        chunk_str  = coerce_to_str(chunk_val)

        if not filter_str or not chunk_str:
            return 0.0

        if filter_str == chunk_str:
            return weight

        if filter_str in chunk_str or chunk_str in filter_str:
            return weight * partial_multiplier

        return 0.0


class TextOverlapStrategy(ScoringStrategy):
    """Rewards chunks whose text shares meaningful tokens with the query."""

    STOPWORDS = STOPWORDS

    def score(self, chunk: Chunk, query: Query, weights: Any) -> float:
        query_tokens = tokenize_metadata(query.text)
        if not query_tokens:
            return 0.0

        chunk_tokens = tokenize_metadata(chunk.text)
        if not chunk_tokens:
            return 0.0

        filtered_query = {token for token in query_tokens if len(token) > 2 and token not in self.STOPWORDS}
        filtered_chunk = {token for token in chunk_tokens if len(token) > 2 and token not in self.STOPWORDS}
        if not filtered_query or not filtered_chunk:
            return 0.0

        overlap = filtered_query & filtered_chunk
        if not overlap:
            return 0.0

        overlap_ratio = len(overlap) / len(filtered_query)
        return min(25.0, overlap_ratio * 20.0)


class BreadcrumbStrategy(ScoringStrategy):
    """Gives a boost to query tokens in breadcrumbs, with hierarchical path routing support."""

    def score(self, chunk: Chunk, query: Query, weights: Any) -> float:
        raw_breadcrumbs = chunk.breadcrumbs or chunk.metadata.get("breadcrumbs")
        if not raw_breadcrumbs:
            return 0.0

        breadcrumb_tokens = tokenize_metadata(raw_breadcrumbs)
        query_tokens = tokenize_metadata(query.text)
        if not breadcrumb_tokens or not query_tokens:
            return 0.0

        overlap = query_tokens & breadcrumb_tokens
        bonus = 0.0

        if overlap:
            fraction = len(overlap) / len(query_tokens)
            bonus += weights.breadcrumb * min(fraction, 1.0)

        breadcrumbs_str = coerce_to_str(raw_breadcrumbs).lower()
        query_lower = query.text.lower()

        # Theme 1: Architecture
        architecture_query_terms = {"arquitectura", "tecnología", "tecnologia", "backend", "frontend", "diseño", "componentes", "base de datos", "database", "bd"}
        architecture_breadcrumb_terms = {"aspectos técnicos", "aspectos tecnicos", "arquitectura", "backend", "frontend", "tecnología", "tecnologia", "tecnológico", "tecnologico"}

        if any(term in query_lower for term in architecture_query_terms):
            if any(term in breadcrumbs_str for term in architecture_breadcrumb_terms):
                bonus += 15.0

        # Theme 2: Roles / Actors
        roles_query_terms = {"operario", "administrador", "taquillero", "empleado", "funciones", "responsabilidades", "rol", "roles", "actor", "actores"}
        roles_breadcrumb_terms = {"actores", "roles", "casos de uso", "control operativo", "manual", "operación", "operacion"}

        if any(term in query_lower for term in roles_query_terms):
            if any(term in breadcrumbs_str for term in roles_breadcrumb_terms):
                bonus += 15.0

        return bonus


class HierarchyStrategy(ScoringStrategy):
    """Prefers explanatory paragraph text over short structural heading stubs."""

    def score(self, chunk: Chunk, query: Query, weights: Any) -> float:
        text = chunk.text or ""
        words_count = len(text.split())

        types = chunk.metadata.get("types", []) or []
        heading_count = sum(1 for t in types if t and str(t).startswith("heading_"))
        para_count = sum(1 for t in types if t and str(t) == "paragraph")

        if heading_count > para_count or words_count < 15:
            return -15.0

        if "paragraph" in types or not any(t and str(t).startswith("heading_") for t in types):
            return weights.hierarchy * 1.5

        return 0.0


class HeadingOverlapStrategy(ScoringStrategy):
    """Rewards exact or partial keyword matches with heading metadata or chunk path."""

    STOPWORDS = STOPWORDS

    def score(self, chunk: Chunk, query: Query, weights: Any) -> float:
        query_text = query.text.lower()
        query_words = [w.strip() for w in query_text.split() if w.strip() and w.strip() not in self.STOPWORDS]

        if not query_words:
            return 0.0

        bonus = 0.0
        headings = [
            chunk.metadata.get("tema"),
            chunk.metadata.get("heading_principal"),
            chunk.metadata.get("heading_secundario"),
            chunk.path
        ]

        for h in headings:
            if not h or h == "unknown" or h == "ROOT":
                continue
            h_lower = str(h).lower()

            if all(word in h_lower for word in query_words):
                bonus += 30.0
                break
            elif any(word in h_lower for word in query_words):
                bonus += 15.0

        return bonus


class NoisePenalizationStrategy(ScoringStrategy):
    """Reduces the score of noise chunks (e.g. annexes, templates, change logs)."""

    NOISE_TERMS = NOISE_TERMS

    def score(self, chunk: Chunk, query: Query, weights: Any) -> float:
        query_lower = query.text.lower()
        if any(term in query_lower for term in self.NOISE_TERMS):
            return 0.0

        text_lower = (chunk.text or "").lower()
        path_lower = (chunk.path or "").lower()

        for term in self.NOISE_TERMS:
            if term in path_lower:
                return -35.0

        for term in self.NOISE_TERMS:
            if term in text_lower[:150]:
                return -25.0

        return 0.0


class DomainKeywordStrategy(ScoringStrategy):
    """Boosts chunks where domain-specific keywords appear in both query and chunk text."""

    DOMAIN_TERMS = DOMAIN_TERMS

    def score(self, chunk: Chunk, query: Query, weights: Any) -> float:
        query_text = query.text.lower()
        chunk_text = chunk.text.lower()
        path_lower = (chunk.path or "").lower()

        bonus = 0.0
        for term in self.DOMAIN_TERMS:
            if term in query_text:
                if term in chunk_text or term in path_lower:
                    bonus += 15.0

        return min(30.0, bonus)


class IntentMatchingStrategy(ScoringStrategy):
    """Provides a boost when the classified query intent matches target chunk metadata."""

    def __init__(self):
        self.classifier = QueryIntentClassifier()

    def score(self, chunk: Chunk, query: Query, weights: Any) -> float:
        intent = self.classifier.classify(query.text)
        if intent == QueryIntent.GENERAL:
            return 0.0

        path_lower = (chunk.path or "").lower()
        breadcrumbs_str = str(chunk.breadcrumbs or chunk.metadata.get("breadcrumbs", "")).lower()
        meta = chunk.metadata

        if intent == QueryIntent.ROLES:
            if meta.get("actor") or "roles" in path_lower or "actores" in breadcrumbs_str:
                return 15.0
        elif intent == QueryIntent.ARCHITECTURE:
            if "arquitectura" in path_lower or "configuración" in path_lower or "tecnología" in path_lower or "base de datos" in path_lower or "aspectos técnicos" in breadcrumbs_str:
                return 15.0
        elif intent == QueryIntent.CASOS_DE_USO:
            if "casos de uso" in path_lower or "prototipado" in path_lower or "cu-" in chunk.text.lower():
                return 15.0
        elif intent == QueryIntent.REQUIREMENTS:
            if meta.get("rf") or meta.get("rnf") or "requisito" in path_lower or "especificación" in path_lower:
                return 15.0

        return 0.0
