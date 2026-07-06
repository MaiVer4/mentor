from typing import Sequence
from app.core.chunk import Chunk
from app.core.query import Query


class SemanticRanker:
    def rank(self, chunks: Sequence[Chunk], query: Query) -> list[Chunk]:
        # Placeholder for future semantic ranking logic.
        # This ranker can combine query similarity, metadata relevance and structural importance.
        return list(chunks)
