"""QueryIntentClassifier: classifies the user query into specific intent categories.

Categorises query text to apply targeted metadata boosting in the ranker.
"""

from __future__ import annotations

import re


class QueryIntent:
    ROLES = "ROLES"
    ARCHITECTURE = "ARCHITECTURE"
    CASOS_DE_USO = "CASOS_DE_USO"
    REQUIREMENTS = "REQUIREMENTS"
    GENERAL = "GENERAL"


from app.config.domain_glossary import INTENT_PATTERNS


class QueryIntentClassifier:
    """Classifies search query text using lightweight regex patterns for fast routing."""

    def __init__(self) -> None:
        self.roles_pattern = re.compile(INTENT_PATTERNS["ROLES"], re.IGNORECASE)
        self.arch_pattern = re.compile(INTENT_PATTERNS["ARCHITECTURE"], re.IGNORECASE)
        self.usecase_pattern = re.compile(INTENT_PATTERNS["CASOS_DE_USO"], re.IGNORECASE)
        self.req_pattern = re.compile(INTENT_PATTERNS["REQUIREMENTS"], re.IGNORECASE)

    def classify(self, text: str) -> str:
        """Classifies the given query text into a QueryIntent category."""
        text_lower = text.lower()
        
        # Check requirements first (highest specificity)
        if self.req_pattern.search(text_lower):
            return QueryIntent.REQUIREMENTS
            
        # Check use cases
        if self.usecase_pattern.search(text_lower):
            return QueryIntent.CASOS_DE_USO

        # Check roles/actors
        if self.roles_pattern.search(text_lower):
            return QueryIntent.ROLES

        # Check architecture
        if self.arch_pattern.search(text_lower):
            return QueryIntent.ARCHITECTURE

        return QueryIntent.GENERAL
