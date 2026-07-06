from typing import Sequence
from app.core.chunk import Chunk
from app.core.query import Query


class PromptBuilder:
    def __init__(self, system_prompt: str | None = None, max_context_chars: int = 2000):
        self.system_prompt = system_prompt or (
            "Eres un instructor senior de ingeniería de software. Responde como un mentor técnico "
            "con explicaciones claras, referencias concretas y sin inventar detalles."
        )
        self.max_context_chars = max_context_chars

    def build(self, query: Query, chunks: Sequence[Chunk]) -> str:
        context = self._build_context(chunks)
        return (
            f"SYSTEM\n{self.system_prompt}\n\n"
            "====================\n\n"
            f"CONTEXTO\n{context}\n\n"
            "====================\n\n"
            f"PREGUNTA\n{query.text.strip()}"
        )

    def _build_context(self, chunks: Sequence[Chunk]) -> str:
        parts = []
        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.metadata
            summary = self._chunk_summary(chunk, index)
            parts.append(summary)
        text = "\n\n".join(parts)
        return text[: self.max_context_chars].strip()

    def _chunk_summary(self, chunk: Chunk, position: int) -> str:
        metadata = chunk.metadata
        path = chunk.path or metadata.get("path", "ROOT")
        section = metadata.get("section", "ROOT")
        module = metadata.get("module", "unknown")
        actor = metadata.get("actor", "unknown")
        return (
            f"Documento {position}:\n"
            f"Ruta: {path}\n"
            f"Sección: {section}\n"
            f"Módulo: {module}\n"
            f"Actor: {actor}\n"
            f"Texto: {chunk.text.strip()}"
        )
