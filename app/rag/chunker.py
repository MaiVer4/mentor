import hashlib
from dataclasses import dataclass
from typing import Iterable, List
from app.core.chunk import Chunk
from app.core.document import Document
from app.config.domain_glossary import STRUCTURAL_TERMS


@dataclass(slots=True)
class ChunkingStrategy:
    max_tokens: int = 600
    overlap: int = 80
    min_tokens: int = 40   # don't emit a chunk below this size unless it's the last one
    preserve_lists: bool = True
    preserve_tables: bool = True
    preserve_code: bool = True


class SmartChunker:
    def __init__(self, strategy: ChunkingStrategy | None = None):
        self.strategy = strategy or ChunkingStrategy()

    def chunk(self, documents: Iterable[Document]) -> List[Chunk]:
        # Split documents that contain simulated headings separated by newlines
        import re
        simulated_heading_pattern = r"^\d+(\.\d+)*\s+[A-ZÁÉÍÓÚÑ]"
        split_docs = []
        for doc in list(documents):
            if not doc.text or "\n" not in doc.text:
                split_docs.append(doc)
                continue

            lines = doc.text.split("\n")
            has_internal_heading = False
            for line in lines[1:]:
                if re.match(simulated_heading_pattern, line.strip()):
                    has_internal_heading = True
                    break

            if not has_internal_heading:
                split_docs.append(doc)
                continue

            current_lines = []
            for i, line in enumerate(lines):
                if i > 0 and re.match(simulated_heading_pattern, line.strip()):
                    if current_lines:
                        split_docs.append(Document(
                            id=f"{doc.id}_l{i}",
                            text="\n".join(current_lines),
                            path=doc.path,
                            breadcrumbs=doc.breadcrumbs,
                            source=doc.source,
                            metadata=doc.metadata.copy(),
                        ))
                    current_lines = [line]
                else:
                    current_lines.append(line)
            if current_lines:
                split_docs.append(Document(
                    id=f"{doc.id}_lend",
                    text="\n".join(current_lines),
                    path=doc.path,
                    breadcrumbs=doc.breadcrumbs,
                    source=doc.source,
                    metadata=doc.metadata.copy(),
                ))

        # Pre-process to fuse empty or short headings into the subsequent content nodes
        processed_docs = self._fuse_empty_headings(split_docs)


        chunks: List[Chunk] = []
        current_docs: List[Document] = []
        current_tokens = 0
        doc_counters: dict[str, int] = {}

        for document in processed_docs:

            doc_tokens = self._estimate_tokens(document.text)

            # If adding the incoming document would exceed max_tokens, try to find an optimal split point
            # to preserve lists, tables, or code blocks before splitting.
            if current_docs and (current_tokens + doc_tokens > self.strategy.max_tokens):
                split_idx = self._find_optimal_split_index(current_docs)
                if split_idx > 0 and split_idx < len(current_docs):
                    prefix_docs = current_docs[:split_idx]
                    flushed = self._flush_chunk(prefix_docs, force=False)
                    for c in flushed:
                        idx = doc_counters.get(c.document_id, 0)
                        c.metadata["chunk_index"] = idx
                        doc_counters[c.document_id] = idx + 1
                    chunks.extend(flushed)
                    current_docs = current_docs[split_idx:]
                    current_tokens = sum(self._estimate_tokens(doc.text) for doc in current_docs)
                else:
                    flushed = self._flush_chunk(current_docs, force=False)
                    for c in flushed:
                        idx = doc_counters.get(c.document_id, 0)
                        c.metadata["chunk_index"] = idx
                        doc_counters[c.document_id] = idx + 1
                    chunks.extend(flushed)
                    current_docs = self._overlap_docs(current_docs)
                    current_tokens = sum(self._estimate_tokens(doc.text) for doc in current_docs)

            # Rule-based boundary (e.g. heading transitions) when budget is not exceeded
            elif self._should_start_new_chunk(document, current_tokens, doc_tokens, current_docs):
                flushed = self._flush_chunk(current_docs, force=False)
                for c in flushed:
                    idx = doc_counters.get(c.document_id, 0)
                    c.metadata["chunk_index"] = idx
                    doc_counters[c.document_id] = idx + 1
                chunks.extend(flushed)
                current_docs = self._overlap_docs(current_docs)
                current_tokens = sum(self._estimate_tokens(doc.text) for doc in current_docs)

            current_docs.append(document)
            current_tokens += doc_tokens

        # Force-flush the last buffer (trailing content must not be dropped)
        flushed = self._flush_chunk(current_docs, force=True)
        for c in flushed:
            idx = doc_counters.get(c.document_id, 0)
            c.metadata["chunk_index"] = idx
            doc_counters[c.document_id] = idx + 1
        chunks.extend(flushed)
        return chunks


    def _find_optimal_split_index(self, docs: List[Document]) -> int:
        """Finds an index in docs to split the chunk, avoiding breaking tables/lists/code.

        Returns 0 if no safe split point is found (fallback to standard cut).
        """
        for i in range(len(docs) - 1, 0, -1):
            prev_doc = docs[i - 1]
            curr_doc = docs[i]

            prev_type = prev_doc.metadata.get("type", "paragraph") or ""
            curr_type = curr_doc.metadata.get("type", "paragraph") or ""

            # Rule 1: Preserve Tables (do not cut between rows of the same table)
            if self.strategy.preserve_tables:
                is_prev_table = prev_type in {"table", "table_row"}
                is_curr_table = curr_type in {"table", "table_row"}
                if is_curr_table and not is_prev_table:
                    return i

            # Rule 2: Preserve Lists (do not cut in the middle of list items)
            if self.strategy.preserve_lists:
                is_prev_list = "list_item" in prev_type
                is_curr_list = "list_item" in curr_type
                if is_curr_list and not is_prev_list:
                    return i

            # Rule 3: Preserve Code Blocks
            if self.strategy.preserve_code:
                if curr_type == "code" and prev_type != "code":
                    return i

        return 0

    def _should_start_new_chunk(
        self,
        document: Document,
        current_tokens: int,
        doc_tokens: int,
        current_docs: List[Document],
    ) -> bool:
        """Decide whether to flush the current buffer and start a new chunk on headings (official or simulated).

        Rules (in priority order):
        1. If the buffer is empty, never cut — just accumulate.
        2. If the incoming document is a heading, only flush when the current
           buffer contains real content (non-heading nodes). This prevents
           emitting heading-only chunks that carry no semantic value.
        3. If the incoming document is a paragraph that starts with section numbers
           (e.g., "8.3 Operario", "9. Diagrama de Casos de Uso"), treat it as a section boundary.
        """
        if not current_docs:
            return False

        # Rule 1: Official Notion heading boundary
        doc_type = document.metadata.get("type", "paragraph") or ""
        if doc_type.startswith("heading_"):
            has_content = any(
                not (d.metadata.get("type", "paragraph") or "").startswith("heading_")
                for d in current_docs
            )
            if has_content:
                return True

        # Rule 2: Simulated heading boundary in paragraph text (e.g. "8.3 Operario", "9. Diagrama...")
        import re
        text_strip = document.text.strip()
        simulated_heading_pattern = r"^\d+(\.\d+)*\s+[A-ZÁÉÍÓÚÑ]"
        if re.match(simulated_heading_pattern, text_strip):
            # Only start new chunk if we already have meaningful content in buffer
            has_content = any(
                not re.match(simulated_heading_pattern, d.text.strip())
                for d in current_docs
            )
            if has_content:
                return True

        return False



    def _flush_chunk(self, documents: List[Document], force: bool = False) -> List[Chunk]:
        """Create a Chunk from the accumulated documents.

        Args:
            documents: Accumulated document nodes.
            force: If True, emit the chunk even when below min_tokens (used
                   at end-of-stream to avoid dropping trailing content).
        """
        if not documents:
            return []

        text = self._join_texts(documents)
        estimated_tokens = self._estimate_tokens(text)

        # Drop heading-only or undersized chunks unless forced (end of stream)
        if not force and estimated_tokens < self.strategy.min_tokens:
            return []

        # Also drop chunks that consist exclusively of headings
        if not force:
            has_real_content = any(
                not d.metadata.get("type", "paragraph").startswith("heading_")
                for d in documents
            )
            if not has_real_content:
                return []

        if not text.strip():
            return []

        chunk_id = f"chunk_{documents[0].id}_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"

        # Combinar metadatos enriquecidos de los documentos del chunk
        merged_metadata = {
            "document_count": len(documents),
            "estimated_tokens": estimated_tokens,
            "fingerprint": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "contains_code": any(doc.metadata.get("contains_code", False) for doc in documents),
            "contains_table": any(doc.metadata.get("contains_table", False) for doc in documents),
            "types": list(sorted(list({doc.metadata.get("type") for doc in documents if doc.metadata.get("type")}))),
        }

        structural_terms = STRUCTURAL_TERMS

        # List of metadata keys to collect and merge as comma-separated unique values
        keys_to_collect = [
            "documento", "capitulo", "seccion", "subseccion", "tema",
            "actor", "module", "rf", "rnf", "requirement_type",
            "scrum_phase", "priority", "fuente", "heading_principal",
            "heading_secundario", "ruta_logica"
        ]

        from app.core.metadata import coerce_to_str
        for key in keys_to_collect:
            vals = set()
            for doc in documents:
                v = doc.metadata.get(key)
                if v:
                    parts = [p.strip().lower() for p in coerce_to_str(v).split(",") if p.strip()]
                    for p in parts:
                        if p not in structural_terms:
                            vals.add(p)
            if vals:
                merged_metadata[key] = ",".join(sorted(list(vals)))
            else:
                merged_metadata[key] = "unknown"

        for doc in documents:
            for key, val in doc.metadata.items():
                if key in keys_to_collect or key in {"document_count", "types", "estimated_tokens", "fingerprint", "contains_code", "contains_table"}:
                    continue
                if key not in merged_metadata:
                    merged_metadata[key] = val


        chunk = Chunk(
            id=chunk_id,
            document_id=documents[0].id,
            text=text,
            path=documents[-1].path,
            breadcrumbs=documents[-1].breadcrumbs,
            metadata=merged_metadata,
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

    def _fuse_empty_headings(self, documents: List[Document]) -> List[Document]:
        """Fuses empty or short headings with the subsequent content nodes in-place."""
        fused_docs: List[Document] = []
        pending_headings: List[Document] = []

        for doc in documents:
            doc_type = doc.metadata.get("type", "paragraph") or ""
            is_heading = doc_type.startswith("heading_") or doc_type in {"child_page", "child_database"}

            if is_heading:
                pending_headings.append(doc)
            else:
                if pending_headings:
                    # Prepend all pending headings text to this content node
                    headings_text = "\n".join(h.text for h in pending_headings if h.text)
                    if headings_text:
                        doc.text = f"{headings_text}\n{doc.text}"
                        # Try to inherit path/breadcrumbs from the heading context
                        doc.path = pending_headings[0].path
                        doc.breadcrumbs = pending_headings[0].breadcrumbs
                    pending_headings = []
                fused_docs.append(doc)

        if pending_headings:
            fused_docs.extend(pending_headings)

        return fused_docs

