"""Context-aware chunk ranker.

Scores each candidate chunk using a weighted combination of strategies.
All weights are configurable via ``RankerWeights``.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Sequence, List

from app.core.chunk import Chunk
from app.core.query import Query
from app.knowledge.rankers.strategies import (
    FieldBonusStrategy,
    TextOverlapStrategy,
    BreadcrumbStrategy,
    HierarchyStrategy,
    HeadingOverlapStrategy,
    NoisePenalizationStrategy,
    DomainKeywordStrategy,
    IntentMatchingStrategy,
    ScoringStrategy,
)


@dataclass
class RankerWeights:
    """Scoring weights for ContextRanker — all fields are configurable."""
    section: float = 25.0
    actor: float = 20.0
    module: float = 18.0
    scrum_phase: float = 16.0
    generic: float = 15.0
    breadcrumb: float = 8.0
    hierarchy: float = 10.0
    partial_multiplier: float = 0.5  # fraction of exact-match bonus for partial hits

    @classmethod
    def from_settings(cls, settings: Any) -> "RankerWeights":
        """Construct from a Settings object when available.

        Falls back to defaults gracefully if any attribute is missing.
        """
        try:
            return cls(
                section=float(settings.ranker_weight_section),
                actor=float(settings.ranker_weight_actor),
                module=float(settings.ranker_weight_module),
                scrum_phase=float(settings.ranker_weight_scrum_phase),
                generic=float(settings.ranker_weight_generic),
                breadcrumb=float(settings.ranker_weight_breadcrumb),
                hierarchy=float(settings.ranker_weight_hierarchy),
                partial_multiplier=float(settings.ranker_weight_partial_match),
            )
        except AttributeError:
            return cls()  # use defaults


from app.core.interfaces.ranker import BaseRanker


class ContextRanker(BaseRanker):
    """Rank chunks by relevance using metadata signals and query context.

    Uses a configurable list of scoring strategies.
    """

    def __init__(
        self,
        weights: RankerWeights | None = None,
        strategies: List[ScoringStrategy] | None = None,
    ) -> None:
        self.weights = weights or RankerWeights()
        self.strategies = strategies or [
            FieldBonusStrategy(),
            TextOverlapStrategy(),
            BreadcrumbStrategy(),
            HierarchyStrategy(),
            HeadingOverlapStrategy(),
            NoisePenalizationStrategy(),
            DomainKeywordStrategy(),
            IntentMatchingStrategy(),
        ]

    def rank(self, chunks: Sequence[Chunk], query: Query) -> list[Chunk]:
        """Return *chunks* sorted by descending relevance score."""
        scored = []
        for chunk in chunks:
            scr = self._score(chunk, query)
            chunk.metadata["score"] = scr
            scored.append((scr, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored]

    def _score(self, chunk: Chunk, query: Query) -> float:
        """Compute the total relevance score for *chunk* given *query* by aggregating strategies."""
        raw_score = chunk.metadata.get("score", 0.0)
        try:
            # Scale RRF score (normally ~0.015) up to a base score range [0, 30.0]
            base_score = min(30.0, float(raw_score) * 1000.0)
        except (TypeError, ValueError):
            base_score = 0.0

        score = base_score
        for strategy in self.strategies:
            score += strategy.score(chunk, query, self.weights)

        # Normalise final score to standard range [0, 100]
        return max(0.0, min(100.0, score))
