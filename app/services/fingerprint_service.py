import hashlib
from app.core.document import Document


class FingerprintService:
    def compute(self, document: Document) -> str:
        text = document.text or ""
        normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        document.metadata["fingerprint"] = digest
        return digest

    def batch_compute(self, documents: list[Document]) -> list[str]:
        return [self.compute(document) for document in documents]
