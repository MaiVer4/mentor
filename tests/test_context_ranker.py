"""Unit tests for ContextRanker metadata robustness.

Verifies that ContextRanker works correctly when:
- breadcrumbs is a str
- breadcrumbs is a list
- breadcrumbs is a tuple
- breadcrumbs is None
- breadcrumbs is an empty list
- metadata fields are None, list, or unexpected types
- score field is missing, None, or non-numeric
"""

import pytest
from app.core.chunk import Chunk
from app.core.query import Query
from app.knowledge.rankers.context import ContextRanker, RankerWeights


def make_chunk(
    chunk_id: str = "c1",
    text: str = "Contenido de prueba con suficientes palabras",
    breadcrumbs=None,
    metadata: dict | None = None,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id="doc1",
        text=text,
        path="/test/path",
        breadcrumbs=breadcrumbs if breadcrumbs is not None else [],
        metadata=metadata or {},
    )


def make_query(text: str = "operario caso de uso", filters: dict | None = None) -> Query:
    return Query(text=text, filters=filters or {}, max_results=5)


# ---------------------------------------------------------------------------
# breadcrumbs type variants
# ---------------------------------------------------------------------------

class TestBreadcrumbsTypeVariants:
    """The primary bug-trigger: ContextRanker must not raise with any breadcrumb type."""

    ranker = ContextRanker()

    def test_breadcrumbs_as_string(self):
        chunk = make_chunk(breadcrumbs="Root > Módulo > Sección")
        query = make_query(text="módulo sección")
        # Must not raise AttributeError
        result = self.ranker.rank([chunk], query)
        assert len(result) == 1

    def test_breadcrumbs_as_list(self):
        chunk = make_chunk(breadcrumbs=["Root", "Módulo", "Sección"])
        query = make_query(text="módulo")
        result = self.ranker.rank([chunk], query)
        assert len(result) == 1

    def test_breadcrumbs_as_tuple(self):
        chunk = make_chunk(breadcrumbs=("Root", "Actor", "CU-01"))
        query = make_query(text="actor cu")
        result = self.ranker.rank([chunk], query)
        assert len(result) == 1

    def test_breadcrumbs_as_none(self):
        chunk = make_chunk(breadcrumbs=None)
        query = make_query()
        result = self.ranker.rank([chunk], query)
        assert len(result) == 1

    def test_breadcrumbs_as_empty_list(self):
        chunk = make_chunk(breadcrumbs=[])
        query = make_query()
        result = self.ranker.rank([chunk], query)
        assert len(result) == 1

    def test_breadcrumbs_as_chroma_repr(self):
        """Chroma serialises breadcrumbs as a Python list repr string."""
        chunk = make_chunk(breadcrumbs="['Root', 'Módulo', 'Sección']")
        query = make_query(text="módulo sección")
        result = self.ranker.rank([chunk], query)
        assert len(result) == 1

    def test_breadcrumbs_in_metadata_as_list(self):
        """breadcrumbs may also arrive via chunk.metadata['breadcrumbs']."""
        chunk = make_chunk(
            breadcrumbs=None,
            metadata={"breadcrumbs": ["Root", "Actor"]}
        )
        query = make_query(text="actor root")
        result = self.ranker.rank([chunk], query)
        assert len(result) == 1

    def test_breadcrumbs_in_metadata_as_string(self):
        chunk = make_chunk(
            breadcrumbs=None,
            metadata={"breadcrumbs": "Root > Actor > CU"}
        )
        query = make_query(text="actor")
        result = self.ranker.rank([chunk], query)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# metadata field type variants (actor, module, section, etc.)
# ---------------------------------------------------------------------------

class TestMetadataFieldTypeVariants:
    ranker = ContextRanker()

    def test_actor_as_string_exact_match(self):
        chunk = make_chunk(metadata={"actor": "operario", "score": 0.5})
        query = make_query(filters={"actor": "operario"})
        score_with_match = sum(
            ranker_score
            for ranker_score, c in [(self.ranker._score(chunk, query), chunk)]
        )
        assert score_with_match > 0.5  # bonus was applied

    def test_actor_as_list(self):
        """actor stored as list must not raise."""
        chunk = make_chunk(metadata={"actor": ["operario", "cliente"]})
        query = make_query(filters={"actor": "operario"})
        # Should work (partial match since "operario" is in the stringified list)
        result = self.ranker.rank([chunk], query)
        assert result  # no exception

    def test_actor_as_none(self):
        chunk = make_chunk(metadata={"actor": None})
        query = make_query(filters={"actor": "operario"})
        result = self.ranker.rank([chunk], query)
        assert result  # no exception

    def test_section_as_none(self):
        chunk = make_chunk(metadata={"section": None})
        query = make_query(filters={"section": "Casos de Uso"})
        result = self.ranker.rank([chunk], query)
        assert result

    def test_module_missing_from_metadata(self):
        chunk = make_chunk(metadata={})
        query = make_query(filters={"module": "Autenticación"})
        result = self.ranker.rank([chunk], query)
        assert result

    def test_heading_level_as_string(self):
        """heading_level should not crash even if stored as string."""
        chunk = make_chunk(metadata={"heading_level": "2"})
        query = make_query()
        result = self.ranker.rank([chunk], query)
        assert result

    def test_heading_level_as_none(self):
        chunk = make_chunk(metadata={"heading_level": None})
        query = make_query()
        result = self.ranker.rank([chunk], query)
        assert result

    def test_score_as_none(self):
        chunk = make_chunk(metadata={"score": None})
        query = make_query()
        result = self.ranker.rank([chunk], query)
        assert result

    def test_score_missing(self):
        chunk = make_chunk(metadata={})
        query = make_query()
        result = self.ranker.rank([chunk], query)
        assert result


# ---------------------------------------------------------------------------
# Ranking correctness (not just no-crash)
# ---------------------------------------------------------------------------

class TestRankingCorrectness:
    ranker = ContextRanker()

    def test_actor_exact_match_ranks_higher(self):
        chunk_match = make_chunk("c1", metadata={"actor": "operario", "score": 0.5})
        chunk_no_match = make_chunk("c2", metadata={"actor": "cliente", "score": 0.5})
        query = make_query(filters={"actor": "operario"})
        ranked = self.ranker.rank([chunk_no_match, chunk_match], query)
        assert ranked[0].id == "c1"

    def test_partial_actor_match_ranks_above_no_match(self):
        chunk_partial = make_chunk("c1", metadata={"actor": "product owner scrum", "score": 0.5})
        chunk_none = make_chunk("c2", metadata={"actor": "taquillero", "score": 0.5})
        query = make_query(filters={"actor": "product owner"})
        ranked = self.ranker.rank([chunk_none, chunk_partial], query)
        assert ranked[0].id == "c1"

    def test_breadcrumb_overlap_increases_score(self):
        chunk_with_overlap = make_chunk(
            "c1",
            text="descripción genérica",
            breadcrumbs=["operario", "casos", "uso"],
            metadata={"score": 0.5},
        )
        chunk_no_overlap = make_chunk(
            "c2",
            text="descripción genérica",
            breadcrumbs=["mantenimiento", "técnico"],
            metadata={"score": 0.5},
        )
        query = make_query(text="operario casos uso")
        ranked = self.ranker.rank([chunk_no_overlap, chunk_with_overlap], query)
        assert ranked[0].id == "c1"

    def test_lexical_overlap_ranks_relevant_chunks_higher(self):
        chunk_relevant = make_chunk(
            "c1",
            text="Módulo de control operativo y temporización realtime para operarios",
            metadata={"score": 0.5},
        )
        chunk_generic = make_chunk(
            "c2",
            text="Contenido genérico sin relación con la pregunta del usuario",
            metadata={"score": 0.5},
        )
        query = make_query(text="qué hace el módulo de control operativo")
        ranked = self.ranker.rank([chunk_generic, chunk_relevant], query)
        assert ranked[0].id == "c1"

    def test_empty_candidates_returns_empty(self):
        query = make_query()
        assert self.ranker.rank([], query) == []
