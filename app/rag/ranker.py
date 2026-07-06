from typing import Sequence
from app.core.chunk import Chunk
from app.core.query import Query


class ContextRanker:
    def rank(self, chunks: Sequence[Chunk], query: Query) -> list[Chunk]:
        scored = [(self._score(chunk, query), chunk) for chunk in chunks]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in scored]

    def _score(self, chunk: Chunk, query: Query) -> float:
        score = float(chunk.metadata.get("score", 0.0))
        score += self._section_match_bonus(chunk, query)
        score += self._actor_match_bonus(chunk, query)
        score += self._module_match_bonus(chunk, query)
        score += self._sprint_match_bonus(chunk, query)
        score += self._hierarchy_bonus(chunk)
        return score

    def _section_match_bonus(self, chunk: Chunk, query: Query) -> float:
        section = query.filters.get("section")
        if section and section == chunk.metadata.get("section"):
            return 25.0
        return 0.0

    def _actor_match_bonus(self, chunk: Chunk, query: Query) -> float:
        actor = query.filters.get("actor")
        if actor and actor == chunk.metadata.get("actor"):
            return 20.0
        return 0.0

    def _module_match_bonus(self, chunk: Chunk, query: Query) -> float:
        module = query.filters.get("module")
        if module and module == chunk.metadata.get("module"):
            return 18.0
        return 0.0

    def _sprint_match_bonus(self, chunk: Chunk, query: Query) -> float:
        scrum_phase = query.filters.get("scrum_phase")
        if scrum_phase and scrum_phase == chunk.metadata.get("scrum_phase"):
            return 16.0
        return 0.0

    def _hierarchy_bonus(self, chunk: Chunk) -> float:
        level = chunk.metadata.get("heading_level")
        if isinstance(level, int):
            return max(0.0, 10.0 - float(level))
        return 0.0
