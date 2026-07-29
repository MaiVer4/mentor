"""PromptBuilder: constructs structured, metadata-rich prompts for the LLM.

Design goals:
- Present each retrieved chunk with its full context (path, actor, module,
  priority, score, breadcrumbs) so the model can cite sources precisely.
- Include explicit anti-hallucination instructions in the system prompt.
- Dynamically adapt the prompt based on detected intent and response type.
- Remain configurable via constructor arguments so it can be adapted to
  different LLM providers without changing call sites.
"""

from __future__ import annotations

from typing import List, Sequence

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

# ---------------------------------------------------------------------------
# Intent-specific instructions appended to the system prompt
# ---------------------------------------------------------------------------
_INTENT_INSTRUCTIONS = {
    "ROLES": """

INSTRUCCIÓN ESPECÍFICA (ROLES/ACTORES):
El usuario pregunta sobre roles, actores o responsabilidades del sistema. Tu respuesta debe:
- Identificar al actor o actores relevantes por su nombre oficial (Operario, Taquillero, Administrador).
- Listar sus responsabilidades y funciones específicas según la documentación.
- Si aplica, indicar con qué módulos o casos de uso interactúa cada actor.
- Citar el documento de origen de cada rol (ej: "Según: PT-ECU-01 > 3.2. Específicos").
""",
    "ARCHITECTURE": """

INSTRUCCIÓN ESPECÍFICA (ARQUITECTURA):
El usuario pregunta sobre la arquitectura o tecnologías del sistema. Tu respuesta debe:
- Describir el patrón arquitectónico utilizado (ej: Cliente-Servidor, MVC, REST).
- Mencionar las tecnologías del backend, frontend y base de datos.
- Incluir detalles de frameworks, lenguajes y herramientas mencionados en la documentación.
- NO describir cómo funciona una tecnología "por defecto"; solo lo que dice la documentación.
""",
    "CASOS_DE_USO": """

INSTRUCCIÓN ESPECÍFICA (CASOS DE USO):
El usuario pregunta sobre casos de uso del sistema. Tu respuesta debe:
- Enumerar los casos de uso identificados con su código (CU-01, CU-02, etc.).
- Describir el propósito de cada caso de uso.
- Indicar los actores involucrados y las relaciones (include, extend) si aplican.
- Referenciar el subsistema o módulo al que pertenecen.
""",
    "REQUIREMENTS": """

INSTRUCCIÓN ESPECÍFICA (REQUISITOS):
El usuario pregunta sobre requisitos funcionales o no funcionales. Tu respuesta debe:
- Enumerar los requisitos con su código oficial (RF01, RNF01, etc.).
- Describir cada requisito de forma clara y concisa.
- Indicar la prioridad y el módulo asociado si está disponible.
- Distinguir claramente entre requisitos funcionales y no funcionales.
""",
    "BASE_DE_DATOS": """

INSTRUCCIÓN ESPECÍFICA (BASE DE DATOS):
El usuario pregunta sobre la base de datos del sistema. Tu respuesta debe:
- Identificar el motor de base de datos utilizado y justificar su selección si la documentación lo explica.
- Describir las tablas, entidades o modelo de datos mencionados.
- Incluir detalles de campos, relaciones o restricciones si están disponibles.
- Mencionar aspectos de integridad transaccional o configuración si aplica.
""",
    "MODULOS": """

INSTRUCCIÓN ESPECÍFICA (MÓDULOS):
El usuario pregunta sobre módulos o subsistemas. Tu respuesta debe:
- Listar los módulos con su código oficial (M01, M02, M03, M04, M05).
- Describir el propósito y funcionalidades principales de cada módulo.
- Indicar qué actores interactúan con cada módulo.
- Mencionar los requisitos funcionales asociados si están disponibles.
""",
    "FLUJO_PROCESO": """

INSTRUCCIÓN ESPECÍFICA (FLUJO/PROCESO):
El usuario pregunta sobre un flujo, proceso o secuencia de pasos. Tu respuesta debe:
- Describir el proceso paso a paso en orden cronológico.
- Identificar los actores que participan en cada etapa.
- Mencionar los módulos o componentes del sistema involucrados.
- Usar una lista numerada para mayor claridad.
- Si el flujo cruza múltiples documentos, integrar la información de todas las fuentes.
""",
    "COMPARACION": """

INSTRUCCIÓN ESPECÍFICA (COMPARACIÓN):
El usuario pide una comparación o diferencia entre conceptos. Tu respuesta debe:
- Presentar cada elemento a comparar con sus características.
- Usar una tabla o listas paralelas para facilitar la comparación.
- Señalar similitudes y diferencias explícitas según la documentación.
- NO inventar diferencias que no estén documentadas.
""",
    "ANALISIS_META": """

INSTRUCCIÓN DE ANÁLISIS PROFUNDO (METADOCUMENTAL Y TRAZABILIDAD):
El usuario solicita una evaluación analítica profunda sobre la trazabilidad, coherencia o completitud de la documentación del sistema. Tu respuesta DEBE ser exhaustiva, estructurada y rigurosa, siguiendo este esquema:

1. **📊 Dictamen / Diagnóstico de Trazabilidad**:
   - Entrega un dictamen directo y objetivo sobre el nivel de trazabilidad evidenciado (Completo, Parcial o No Evidenciado).

2. **🔗 Cadenas de Conexión Identificadas (Mapeo entre Documentos)**:
   - Examina en detalle cómo se interrelacionan los fragmentos de los distintos documentos (ej: Requisitos ERS-02 ↔ Casos de Uso ECU-01 ↔ Módulos M01-M05 ↔ Bitácora de Seguimiento ↔ Historias de Usuario ↔ Manuales BD).
   - Cita la fuente exacta (`Según: [Documento] > [Sección]`) para cada vínculo identificado.

3. **🔎 Análisis de Brechas y Vacíos Documentales**:
   - Identifica con precisión qué componentes, requisitos o flujos carecen de referencias cruzadas o trazabilidad explícita en los fragmentos disponibles.
   - Señala si faltan vínculos entre requisitos funcionales y casos de prueba, o entre historias de usuario y módulos.

4. **📋 Recomendaciones y Conclusión Técnica**:
   - Ofrece recomendaciones de ingeniería de software para cerrar las brechas identificadas (ej: adopción de una Matriz de Trazabilidad de Requisitos - RTM, estandarización de identificadores cruzados RF-CU-CP).
""",
    "GENERAL": "",
}

# ---------------------------------------------------------------------------
# Response-type-specific format instructions
# ---------------------------------------------------------------------------
_RESPONSE_FORMAT_INSTRUCTIONS = {
    "LISTA": """

FORMATO DE RESPUESTA: El usuario espera una LISTA. Presenta tu respuesta como una lista numerada o con viñetas. Incluye todos los elementos relevantes sin omitir ninguno.""",
    "EXPLICACION": """

FORMATO DE RESPUESTA: El usuario espera una EXPLICACIÓN DETALLADA. Desarrolla tu respuesta con párrafos claros, incluyendo el contexto necesario, los detalles técnicos y las relaciones entre componentes.""",
    "RESUMEN": """

FORMATO DE RESPUESTA: El usuario espera un RESUMEN. Sé conciso y directo. Presenta los puntos clave en formato breve sin perder información esencial.""",
    "COMPARACION": """

FORMATO DE RESPUESTA: El usuario espera una COMPARACIÓN. Usa una estructura que facilite comparar lado a lado (tabla, listas paralelas o secciones claramente diferenciadas).""",
    "DEFINICION": """

FORMATO DE RESPUESTA: El usuario espera una DEFINICIÓN. Comienza con una definición clara y concisa del concepto, seguida de detalles adicionales del contexto.""",
    "GENERAL": "",
}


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

    def build(
        self,
        query: Query,
        chunks: Sequence[Chunk],
        intent: str = "GENERAL",
        response_type: str = "GENERAL",
    ) -> str:
        """Build a dynamic prompt adapted to the query's intent and expected response format."""
        # Compose the system prompt dynamically
        dynamic_system = self.system_prompt
        dynamic_system += _INTENT_INSTRUCTIONS.get(intent, "")
        dynamic_system += _RESPONSE_FORMAT_INSTRUCTIONS.get(response_type, "")

        # Deep analysis queries get larger context window (8000 chars)
        context_limit = 8000 if intent == "ANALISIS_META" else self.max_context_chars

        # Mitigate "Lost in the Middle" by placing the most relevant chunks at the beginning and end
        reordered_chunks = self._reorder_lost_in_the_middle(chunks)
        context = self._build_context(reordered_chunks, max_context_chars=context_limit)
        return (
            f"SYSTEM\n{dynamic_system}\n\n"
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

    def _build_context(self, chunks: Sequence[Chunk], max_context_chars: int | None = None) -> str:
        limit = max_context_chars or self.max_context_chars
        parts = []
        total_chars = 0
        for index, chunk in enumerate(chunks, start=1):
            block = self._chunk_block(chunk, index)
            if total_chars + len(block) > limit:
                # Try to include a truncated version of this chunk
                remaining = limit - total_chars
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
