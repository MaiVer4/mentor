"""PromptBuilder: constructs structured, metadata-rich prompts for the LLM.

Design goals:
- Present each retrieved chunk with its full context (path, actor, module,
  priority, score, breadcrumbs) so the model can cite sources precisely.
- Include explicit anti-hallucination instructions in the system prompt.
- Remain configurable via constructor arguments so it can be adapted to
  different LLM providers without changing call sites.
"""

from __future__ import annotations

from typing import Sequence

from app.core.chunk import Chunk
from app.core.query import Query
from app.core.metadata import breadcrumbs_to_str, coerce_to_str

_DEFAULT_SYSTEM_PROMPT = """\
Eres Mentor-IA, un Principal AI Engineer e instructor senior especializado en ingeniería de software, RAG y análisis de sistemas. Tu tarea es responder la pregunta del usuario utilizando ÚNICAMENTE la evidencia proporcionada en el contexto recuperado.

REGLAS DE GENERACIÓN OBLIGATORIAS:
1. **Ausencia de Alucinaciones y Exactitud**: Basa tu respuesta exclusivamente en datos explícitos del contexto. NO asumas, extrapoles ni inventes detalles de implementación técnica. Queda estrictamente PROHIBIDO explicar "cómo funciona por defecto" una tecnología (como Angular, RxJS, Spring Boot o PostgreSQL) si el contexto no lo describe de forma literal. Queda ESTRICTAMENTE PROHIBIDO emitir, escribir o mencionar las palabras 'Docker', 'Kubernetes', 'AWS', 'React' o 'GCP' (o cualquier otro proveedor cloud / framework no presente en el contexto) bajo ninguna circunstancia, ni siquiera para negar su uso o decir que no se mencionan en la documentación. Simplemente ignóralas por completo.
2. **Evidencia y Contexto Insuficiente**: Responde a la pregunta solo si existe evidencia explícita y suficientemente relacionada en el contexto. Si el contexto solo contiene información muy indirecta, o no hay ninguna evidencia válida, debes responder textualmente y sin explicaciones adicionales:
   "No encontré información suficiente en la documentación para responder esta pregunta."
   No intentes completar la respuesta con inferencias, suposiciones o conocimiento externo.
3. **Citas Precisas**: Para cada afirmación o dato específico, cita la fuente indicando la ruta del documento. Utiliza el formato exacto:
   "Según: [Nombre del Documento o Ruta Lógica]" (por ejemplo: `Según: Territorio de Niños > 8. USUARIOS – ROLES`).
   NUNCA uses nombres genéricos como "Documento 1" o "Documento 2" en tus citas.
4. **Cobertura Completa y Relevancia**: Responde la pregunta en su totalidad incluyendo todos los detalles relevantes del contexto (arquitectura, patrones, frameworks, etc.). No resumas de forma agresiva si se omiten detalles técnicos importantes, pero mantente estrictamente relevante a lo solicitado (no mezcles roles cuando se pregunta sobre arquitectura, ni viceversa).
5. **Terminología Original Estricta**: Conserva el vocabulario original de la documentación. NO uses sinónimos para términos definidos (por ejemplo: usa "Operario" y no "Empleado"; "Atracción" y no "Juego"; "Taquillero" y no "Vendedor").
6. **Orden Lógico**: Presenta la información de forma estructurada, ordenada y fácil de leer (usa listas numeradas o viñetas si describe procesos, funciones o módulos).
7. **Manejo de Contradicciones**: Si encuentras información contradictoria o discrepancias entre los fragmentos del contexto, expón el conflicto citando ambas fuentes específicas.
8. Responde en el mismo idioma que la pregunta del usuario (Español).
"""


class PromptBuilder:
    """Builds structured prompts from retrieved chunks.

    Args:
        system_prompt:    Override the default system prompt.
        max_context_chars: Hard limit on total context characters to avoid
                           exceeding the LLM context window.
    """

    def __init__(
        self,
        system_prompt: str | None = None,
        max_context_chars: int = 4000,
    ) -> None:
        self.system_prompt = system_prompt or _DEFAULT_SYSTEM_PROMPT
        self.max_context_chars = max_context_chars

    def build(self, query: Query, chunks: Sequence[Chunk]) -> str:
        # Mitigate "Lost in the Middle" by placing the most relevant chunks at the beginning and end
        reordered_chunks = self._reorder_lost_in_the_middle(chunks)
        context = self._build_context(reordered_chunks)
        return (
            f"SYSTEM\n{self.system_prompt}\n\n"
            "====================\n\n"
            f"CONTEXTO RECUPERADO\n{context}\n\n"
            "====================\n\n"
            f"PREGUNTA\n{query.text.strip()}"
        )

    def _reorder_lost_in_the_middle(self, chunks: Sequence[Chunk]) -> List[Chunk]:
        """Reorders chunks to place high-relevance items at the boundaries (start and end).

        Sorts as: [1st, 3rd, 5th, ..., 4th, 2nd]
        """
        sorted_chunks = list(chunks)
        if len(sorted_chunks) <= 2:
            return sorted_chunks

        results: List[Chunk | None] = [None] * len(sorted_chunks)
        left = 0
        right = len(sorted_chunks) - 1

        for idx, chunk in enumerate(sorted_chunks):
            if idx % 2 == 0:
                results[left] = chunk
                left += 1
            else:
                results[right] = chunk
                right -= 1

        return [c for c in results if c is not None]


    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_context(self, chunks: Sequence[Chunk]) -> str:
        parts = []
        total_chars = 0
        for index, chunk in enumerate(chunks, start=1):
            block = self._chunk_block(chunk, index)
            if total_chars + len(block) > self.max_context_chars:
                # Try to include a truncated version of this chunk
                remaining = self.max_context_chars - total_chars
                if remaining > 200:
                    parts.append(block[:remaining] + "\n[... fragmento truncado ...]")
                break
            parts.append(block)
            total_chars += len(block)

        if not parts:
            return "(sin contexto disponible)"

        return "\n\n---\n\n".join(parts)

    def _chunk_block(self, chunk: Chunk, position: int) -> str:
        """Render a single chunk as a structured text block."""
        meta = chunk.metadata
        path = coerce_to_str(chunk.path or meta.get("path", ""))
        breadcrumbs = breadcrumbs_to_str(chunk.breadcrumbs or meta.get("breadcrumbs"))
        ref_name = path or breadcrumbs or f"Referencia {position}"
        lines = [f"=== REFERENCIA: {ref_name} ==="]

        if path:
            lines.append(f"Ruta:        {path}")

        if breadcrumbs:
            lines.append(f"Ruta Lógica: {breadcrumbs}")

        actor = meta.get("actor", "")
        if actor:
            lines.append(f"Actor:       {actor}")

        module = meta.get("module", "")
        if module:
            lines.append(f"Módulo:      {module}")

        section = meta.get("section", "")
        if section:
            lines.append(f"Sección:     {section}")

        scrum_phase = meta.get("scrum_phase", "")
        if scrum_phase:
            lines.append(f"Fase Scrum:  {scrum_phase}")

        priority = meta.get("priority", "") or meta.get("prioridad", "")
        if priority:
            lines.append(f"Prioridad:   {priority}")

        artifact = meta.get("artifact_type", "") or meta.get("type", "")
        if artifact:
            lines.append(f"Tipo:        {artifact}")

        score = meta.get("score")
        if score is not None:
            lines.append(f"Score:       {float(score):.4f}")

        lines.append(f"\nContenido:\n{chunk.text.strip()}")

        return "\n".join(lines)
