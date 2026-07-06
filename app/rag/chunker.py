import hashlib
from dataclasses import dataclass
from typing import Iterable, List
from app.core.chunk import Chunk
from app.core.document import Document


@dataclass(slots=True)
class ChunkingStrategy:
    max_tokens: int = 600
    overlap: int = 80
    preserve_lists: bool = True
    preserve_tables: bool = True
    preserve_code: bool = True


class SmartChunker:
    def __init__(self, strategy: ChunkingStrategy | None = None):
        self.strategy = strategy or ChunkingStrategy()

    def chunk(self, documents: Iterable[Document]) -> List[Chunk]:
        chunks: List[Chunk] = []
        current_docs: List[Document] = []
        current_tokens = 0

        for document in documents:
            doc_tokens = self._estimate_tokens(document.text)
            doc_type = document.metadata.get("type", "paragraph")

            if self._should_start_new_chunk(document, current_tokens, doc_tokens, current_docs):
                chunks.extend(self._flush_chunk(current_docs))
                current_docs = self._overlap_docs(current_docs)
                current_tokens = sum(self._estimate_tokens(doc.text) for doc in current_docs)

            current_docs.append(document)
            current_tokens += doc_tokens

        chunks.extend(self._flush_chunk(current_docs))
        return chunks

    def _should_start_new_chunk(
        self,
        document: Document,
        current_tokens: int,
        doc_tokens: int,
        current_docs: List[Document],
    ) -> bool:
        if not current_docs:
            return False

        if current_tokens + doc_tokens > self.strategy.max_tokens:
            return True

        doc_type = document.metadata.get("type", "paragraph")
        if doc_type.startswith("heading_") and current_docs:
            return True

        return False

    def _flush_chunk(self, documents: List[Document]) -> List[Chunk]:
        if not documents:
            return []

        text = self._join_texts(documents)
        chunk_id = f"chunk_{documents[0].id}_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"
        chunk = Chunk(
            id=chunk_id,
            document_id=documents[0].id,
            text=text,
            path=documents[-1].path,
            breadcrumbs=documents[-1].breadcrumbs,
            metadata={
                "document_count": len(documents),
                "types": [doc.metadata.get("type") for doc in documents],
                "estimated_tokens": self._estimate_tokens(text),
                "fingerprint": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            },
        )
        return [chunk]

    def _join_texts(self, documents: List[Document]) -> str:
        parts: List[str] = []
        for doc in documents:
            if doc.text:
                parts.append(doc.text)
        return "\n\n".join(parts).strip()

    def _overlap_docs(self, documents: List[Document]) -> List[Document]:
        if not self.strategy.overlap or not documents:
            return []

        overlap_tokens = 0
        overlap_docs: List[Document] = []

        for doc in reversed(documents):
            tokens = self._estimate_tokens(doc.text)
            if overlap_tokens + tokens > self.strategy.overlap:
                break
            overlap_docs.insert(0, doc)
            overlap_tokens += tokens

        return overlap_docs

    def _estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        return max(1, len(text.split()))
