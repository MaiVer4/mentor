import logging
from typing import Iterable, List
from app.core.document import Document
from .normalizer import DocumentNormalizer
from .validator import DocumentValidator
from .enricher import DocumentEnricher
from .quality import DocumentQualityScorer

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Runs documents through normalise → validate → quality-score → enrich.

    Template/placeholder documents are rejected after the quality-scoring step
    so they never reach the chunker or vector store. Their rejection is logged
    at DEBUG level (with the quality_flags that triggered rejection) so the
    content author can review them.
    """

    def __init__(self, template_threshold: float = 0.35):
        self.normalizer = DocumentNormalizer()
        self.validator = DocumentValidator()
        self.quality_scorer = DocumentQualityScorer(template_threshold=template_threshold)
        self.enricher = DocumentEnricher()

    def run(self, documents: Iterable[Document]) -> List[Document]:
        clean_documents: List[Document] = []

        for doc in documents:
            doc = self.normalizer.normalize(doc)

            if not self.validator.validate(doc):
                continue

            # Quality gate: reject templates and placeholder documents.
            # The scorer writes quality_score / is_template / quality_flags
            # into doc.metadata so the result is auditable even though the
            # document itself is dropped from the pipeline.
            doc = self.quality_scorer.enrich(doc)
            if doc.metadata.get("is_template"):
                flags = doc.metadata.get("quality_flags", [])
                score = doc.metadata.get("quality_score", 0.0)
                logger.debug(
                    "Rejected template document %s (score=%.3f, flags=%s): %.80r",
                    doc.id, score, flags, doc.text,
                )
                continue

            doc = self.enricher.enrich(doc)
            clean_documents.append(doc)

        return clean_documents

