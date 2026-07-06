from typing import Iterable, List
from app.core.document import Document
from .normalizer import DocumentNormalizer
from .validator import DocumentValidator
from .enricher import DocumentEnricher


class IngestionPipeline:

    def __init__(self):
        self.normalizer = DocumentNormalizer()
        self.validator = DocumentValidator()
        self.enricher = DocumentEnricher()

    def run(self, documents: Iterable[Document]) -> List[Document]:
        clean_documents: List[Document] = []

        for doc in documents:
            doc = self.normalizer.normalize(doc)

            if not self.validator.validate(doc):
                continue

            doc = self.enricher.enrich(doc)
            clean_documents.append(doc)

        return clean_documents
