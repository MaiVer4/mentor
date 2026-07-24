"""Unit tests for app.core.metadata normalization module.

Tests cover:
- coerce_to_str: str, list, tuple, None, repr-of-list, int, bool
- coerce_to_list: all the above types
- normalize_breadcrumbs: the specific Chroma repr format
- tokenize_metadata: str, list, tuple, None, repr-of-list
- breadcrumbs_to_str: formatting with custom separator
"""

import pytest
from app.core.metadata import (
    coerce_to_str,
    coerce_to_list,
    normalize_breadcrumbs,
    tokenize_metadata,
    breadcrumbs_to_str,
)


class TestCoerceToStr:
    def test_none_returns_empty(self):
        assert coerce_to_str(None) == ""

    def test_empty_string(self):
        assert coerce_to_str("") == ""

    def test_plain_string(self):
        assert coerce_to_str("Hello World") == "hello world"

    def test_string_with_whitespace(self):
        assert coerce_to_str("  Trimmed  ") == "trimmed"

    def test_list_of_strings(self):
        result = coerce_to_str(["Alpha", "Beta", "Gamma"])
        assert "alpha" in result and "beta" in result and "gamma" in result

    def test_empty_list(self):
        assert coerce_to_str([]) == ""

    def test_list_with_none_elements(self):
        result = coerce_to_str(["Hello", None, "World"])
        assert "hello" in result and "world" in result

    def test_tuple_of_strings(self):
        result = coerce_to_str(("A", "B"))
        assert "a" in result and "b" in result

    def test_integer(self):
        assert coerce_to_str(42) == "42"

    def test_boolean(self):
        assert coerce_to_str(True) == "true"

    def test_float(self):
        assert "3.14" in coerce_to_str(3.14)

    def test_custom_separator(self):
        result = coerce_to_str(["X", "Y"], separator=" > ")
        assert "x > y" == result


class TestCoerceToList:
    def test_none_returns_empty_list(self):
        assert coerce_to_list(None) == []

    def test_plain_list(self):
        assert coerce_to_list(["a", "b"]) == ["a", "b"]

    def test_empty_list(self):
        assert coerce_to_list([]) == []

    def test_list_with_empty_elements(self):
        result = coerce_to_list(["a", "", "b", "  "])
        assert result == ["a", "b"]

    def test_tuple(self):
        assert coerce_to_list(("x", "y")) == ["x", "y"]

    def test_plain_string(self):
        assert coerce_to_list("hello") == ["hello"]

    def test_empty_string(self):
        assert coerce_to_list("") == []

    def test_none_value(self):
        assert coerce_to_list(None) == []

    def test_repr_of_list(self):
        """Chroma serialises breadcrumbs as their Python repr."""
        result = coerce_to_list("['Root', 'Module', 'Section']")
        assert result == ["Root", "Module", "Section"]

    def test_repr_of_list_with_spaces(self):
        result = coerce_to_list("['Notion Root', 'Módulo Ventas', 'CU-01']")
        assert result == ["Notion Root", "Módulo Ventas", "CU-01"]

    def test_malformed_repr_falls_back_to_string(self):
        result = coerce_to_list("[not a valid repr")
        assert len(result) == 1  # treated as plain string

    def test_integer(self):
        assert coerce_to_list(99) == ["99"]


class TestNormalizeBreadcrumbs:
    """Focused tests for breadcrumb parsing — the primary bug trigger."""

    def test_none(self):
        assert normalize_breadcrumbs(None) == []

    def test_empty_list(self):
        assert normalize_breadcrumbs([]) == []

    def test_list_of_strings(self):
        assert normalize_breadcrumbs(["Root", "Module"]) == ["Root", "Module"]

    def test_tuple_of_strings(self):
        assert normalize_breadcrumbs(("Root", "Module")) == ["Root", "Module"]

    def test_plain_string(self):
        assert normalize_breadcrumbs("Root") == ["Root"]

    def test_empty_string(self):
        assert normalize_breadcrumbs("") == []

    def test_chroma_repr_format(self):
        """The critical case: Chroma stores breadcrumbs as repr of list."""
        raw = "['Notion Root', 'Módulo', 'Sección CU']"
        result = normalize_breadcrumbs(raw)
        assert result == ["Notion Root", "Módulo", "Sección CU"]

    def test_chroma_repr_single_element(self):
        result = normalize_breadcrumbs("['Único elemento']")
        assert result == ["Único elemento"]

    def test_chroma_repr_empty_list(self):
        result = normalize_breadcrumbs("[]")
        assert result == []

    def test_list_with_none_elements(self):
        result = normalize_breadcrumbs(["Root", None, "Module"])
        assert "Root" in result and "Module" in result
        assert None not in result


class TestBreadcrumbsToStr:
    def test_list(self):
        assert breadcrumbs_to_str(["A", "B", "C"]) == "A > B > C"

    def test_chroma_repr(self):
        result = breadcrumbs_to_str("['A', 'B']")
        assert result == "A > B"

    def test_none(self):
        assert breadcrumbs_to_str(None) == ""

    def test_custom_separator(self):
        assert breadcrumbs_to_str(["X", "Y"], separator=" / ") == "X / Y"


class TestTokenizeMetadata:
    def test_plain_string(self):
        tokens = tokenize_metadata("Hola mundo")
        assert "hola" in tokens and "mundo" in tokens

    def test_list_of_strings(self):
        tokens = tokenize_metadata(["casos", "de", "uso"])
        assert "casos" in tokens and "uso" in tokens

    def test_tuple(self):
        tokens = tokenize_metadata(("actor", "operario"))
        assert "actor" in tokens and "operario" in tokens

    def test_none_returns_empty_set(self):
        assert tokenize_metadata(None) == set()

    def test_empty_string(self):
        assert tokenize_metadata("") == set()

    def test_chroma_repr_breadcrumbs(self):
        tokens = tokenize_metadata("['Módulo', 'Casos de Uso']")
        assert "módulo" in tokens or "casos" in tokens
