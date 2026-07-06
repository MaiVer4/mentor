from typing import Sequence
from app.core.chunk import Chunk
from app.core.query import Query


class ContextRanker:
    def rank(self, chunks: Sequence[Chunk], query: Query) -> list[Chunk]:
        scored = [(self._score(chunk, query), chunk) for chunk in chunks]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored]

    def _score(self, chunk: Chunk, query: Query) -> float:
        score = float(chunk.metadata.get("score", 0.0))
        score += self._filter_match_bonus(chunk, query)
        score += self._heading_priority(chunk)
        return score

    def _filter_match_bonus(self, chunk: Chunk, query: Query) -> float:
        bonus = 0.0
        for key, value in query.filters.items():
            if value and chunk.metadata.get(key) == value:
                bonus += 20.0
        return bonus

    def _heading_priority(self, chunk: Chunk) -> float:
        level = chunk.metadata.get("heading_level")
        if isinstance(level, int):
            return max(0.0, 10.0 - float(level))
        return 0.0
