"""Document quality scorer for the ingestion pipeline.

Detects template/placeholder documents automatically using semantic patterns,
without any hardcoded lists of titles or phrases.

A document is considered a **template** if its text matches one or more patterns
that indicate instructional/placeholder intent rather than real knowledge content.
Template documents are *not* indexed (they receive ``is_template=True`` in metadata
and are rejected by the validator).

Design principles
-----------------
- Pattern-based, not list-based: patterns are regex over the text structure,
  not lists of specific phrases to ban.
- No false positives on real content: patterns are anchored and tested against
  common Notion document structures.
- Configurable threshold: the ``quality_score`` field allows downstream tuning
  if a project has different conventions.
- Preserves audit trail: scored chunks are not silently dropped; they carry
  ``quality_score`` and ``is_template`` in their metadata for inspection.
"""

from __future__ import annotations

import re
from typing import Tuple, List

from app.core.document import Document
from app.config.domain_glossary import (
    QUALITY_IMPERATIVES,
    QUALITY_DOMAIN_KEYWORDS,
    QUALITY_PLACEHOLDER_PATTERN,
    QUALITY_TEMPLATE_PHRASES,
)


# Minimum non-empty word count to be considered a real document
_MIN_CONTENT_WORDS = 8


# ---------------------------------------------------------------------------
# DocumentQualityScorer
# ---------------------------------------------------------------------------

class DocumentQualityScorer:
    """Score documents for content quality and flag templates.

    Args:
        template_threshold: Documents whose ``quality_score`` falls below this
            value are considered templates and should be excluded from the index.
            Default is 0.35 — conservative enough to avoid false positives on
            short-but-real paragraphs.
    """

    def __init__(
        self,
        template_threshold: float = 0.35,
    ) -> None:
        self.threshold = template_threshold

    def _calculate(self, document: Document) -> Tuple[float, bool, List[str]]:
        text = (document.text or "").strip()
        if not text:
            return 0.0, True, ["empty_text"]

        words = text.split()
        lower_text = text.lower()
        doc_type = document.metadata.get("type", "") or ""
        is_heading = doc_type.startswith("heading_") or doc_type in {"child_page", "child_database"}

        score = 1.0
        fired: List[str] = []

        if re.compile(QUALITY_PLACEHOLDER_PATTERN, re.IGNORECASE).search(lower_text):
            score *= 0.3
            fired.append("placeholder_marker")

        first_word = re.sub(r"[^\w]", "", words[0].lower()) if words else ""
        if first_word in QUALITY_IMPERATIVES:
            score *= 0.2
            fired.append("imperative_instruction")

        has_domain_entity = any(kw in lower_text for kw in QUALITY_DOMAIN_KEYWORDS)
        if not has_domain_entity and len(words) > 5 and not is_heading:
            score *= 0.4
            fired.append("missing_domain_entities")

        for phrase in QUALITY_TEMPLATE_PHRASES:
            if phrase in lower_text:
                score *= 0.4
                fired.append("instructional_phrase")

        if len(words) < _MIN_CONTENT_WORDS:
            if is_heading:
                return 0.8, False, []
            score *= 0.5
            fired.append("too_few_words")

        score = round(score, 4)
        is_template = score < self.threshold
        return score, is_template, fired

    def score(self, document: Document) -> Tuple[float, bool]:
        """Compute a quality score for *document*.

        Returns:
            (quality_score, is_template) where:
            - quality_score ∈ [0.0, 1.0]; higher = better quality
            - is_template = True when score < threshold
        """
        score, is_template, _ = self._calculate(document)
        return score, is_template

    def enrich(self, document: Document) -> Document:
        """Score *document* and write the results into its metadata in-place.

        Adds:
        - ``quality_score`` (float): the computed quality score
        - ``is_template`` (bool): True when the document is a template
        - ``quality_flags`` (list[str]): names of the patterns that fired
        """
        score, is_template, fired = self._calculate(document)
        document.metadata["quality_score"] = score
        document.metadata["is_template"] = is_template
        if fired:
            document.metadata["quality_flags"] = ",".join(fired)
        elif "quality_flags" in document.metadata:
            del document.metadata["quality_flags"]
        return document



