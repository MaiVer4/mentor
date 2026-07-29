"""QueryIntentClassifier: classifies the user query into specific intent categories.

Categorises query text to apply targeted metadata boosting in the ranker
and to select the appropriate dynamic prompt template.
"""

from __future__ import annotations

import re


class QueryIntent:
    ROLES = "ROLES"
    ARCHITECTURE = "ARCHITECTURE"
    CASOS_DE_USO = "CASOS_DE_USO"
    REQUIREMENTS = "REQUIREMENTS"
    BASE_DE_DATOS = "BASE_DE_DATOS"
    MODULOS = "MODULOS"
    FLUJO_PROCESO = "FLUJO_PROCESO"
    COMPARACION = "COMPARACION"
    ANALISIS_META = "ANALISIS_META"
    GENERAL = "GENERAL"


class ResponseType:
    """Classifies the expected response format based on user query phrasing."""
    LISTA = "LISTA"
    EXPLICACION = "EXPLICACION"
    RESUMEN = "RESUMEN"
    COMPARACION = "COMPARACION"
    DEFINICION = "DEFINICION"
    GENERAL = "GENERAL"


from app.config.domain_glossary import INTENT_PATTERNS


class QueryIntentClassifier:
    """Classifies search query text using lightweight regex patterns for fast routing."""

    _RESPONSE_PATTERNS = {
        ResponseType.LISTA: re.compile(
            r'\b(cu[aá]les|enumera|lista|qu[eé] .*existen|cu[aá]ntos|menciona|nombra|todos los|todas las)\b',
            re.IGNORECASE,
        ),
        ResponseType.EXPLICACION: re.compile(
            r'\b(expl[ií]ca|c[oó]mo funciona|c[oó]mo se|detalla|describe|por qu[eé]|cu[aá]l es el proceso|flujo)\b',
            re.IGNORECASE,
        ),
        ResponseType.RESUMEN: re.compile(
            r'\b(resume|resumen|sintetiza|en resumen|brevemente|panorama|visi[oó]n general)\b',
            re.IGNORECASE,
        ),
        ResponseType.COMPARACION: re.compile(
            r'\b(compara|diferencia|versus|vs|similitud|contraste|distinto|igual)\b',
            re.IGNORECASE,
        ),
        ResponseType.DEFINICION: re.compile(
            r'\b(qu[eé] es|qu[eé] significa|defin[eéi]|concepto de|a qu[eé] se refiere)\b',
            re.IGNORECASE,
        ),
    }

    def __init__(self) -> None:
        self.roles_pattern = re.compile(INTENT_PATTERNS["ROLES"], re.IGNORECASE)
        self.arch_pattern = re.compile(INTENT_PATTERNS["ARCHITECTURE"], re.IGNORECASE)
        self.usecase_pattern = re.compile(INTENT_PATTERNS["CASOS_DE_USO"], re.IGNORECASE)
        self.req_pattern = re.compile(INTENT_PATTERNS["REQUIREMENTS"], re.IGNORECASE)
        self.db_pattern = re.compile(INTENT_PATTERNS["BASE_DE_DATOS"], re.IGNORECASE)
        self.modules_pattern = re.compile(INTENT_PATTERNS["MODULOS"], re.IGNORECASE)
        self.flow_pattern = re.compile(INTENT_PATTERNS["FLUJO_PROCESO"], re.IGNORECASE)
        self.compare_pattern = re.compile(INTENT_PATTERNS["COMPARACION"], re.IGNORECASE)
        self.meta_pattern = re.compile(INTENT_PATTERNS["ANALISIS_META"], re.IGNORECASE)

    def classify(self, text: str) -> str:
        """Classifies the given query text into a QueryIntent category."""
        text_lower = text.lower()

        # Check meta/analytical questions first (e.g. traceability across requirements)
        if self.meta_pattern.search(text_lower):
            return QueryIntent.ANALISIS_META

        if self.req_pattern.search(text_lower):
            return QueryIntent.REQUIREMENTS

        if self.compare_pattern.search(text_lower):
            return QueryIntent.COMPARACION

        if self.flow_pattern.search(text_lower):
            return QueryIntent.FLUJO_PROCESO

        if self.usecase_pattern.search(text_lower):
            return QueryIntent.CASOS_DE_USO

        if self.db_pattern.search(text_lower):
            return QueryIntent.BASE_DE_DATOS

        if self.modules_pattern.search(text_lower):
            return QueryIntent.MODULOS

        if self.roles_pattern.search(text_lower):
            return QueryIntent.ROLES

        if self.arch_pattern.search(text_lower):
            return QueryIntent.ARCHITECTURE

        return QueryIntent.GENERAL

    def classify_response_type(self, text: str) -> str:
        """Classifies the expected response format from the query phrasing."""
        for rtype, pattern in self._RESPONSE_PATTERNS.items():
            if pattern.search(text):
                return rtype
        return ResponseType.GENERAL
