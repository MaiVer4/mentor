"""Metadata normalization utilities.

All RAG components (retrievers, rankers, enrichers, prompt builders) should use
these helpers before calling any string method on metadata values, because metadata
can arrive in different shapes depending on the source:

- From Chroma: breadcrumbs are serialized as a string (repr of a list)
- From the chunker: metadata values are merged from multiple documents and may
  have heterogeneous types
- From external loaders: types are generally not guaranteed

Public API
----------
coerce_to_str(value, separator=" ") -> str
    Convert any metadata value to a clean, lower-cased string.

coerce_to_list(value) -> list[str]
    Convert any metadata value to a list of non-empty strings.

normalize_breadcrumbs(value) -> list[str]
    Parse breadcrumbs regardless of whether they arrive as a list, tuple,
    JSON-like string (repr), plain string, or None.

MetadataNormalizer (class)
    Stateless helper class that exposes all helpers as static/class methods,
    useful for injection in components that prefer OOP style.
"""

from __future__ import annotations

import ast
import re
from typing import Any, List


# ---------------------------------------------------------------------------
# Low-level converters
# ---------------------------------------------------------------------------

def coerce_to_str(value: Any, separator: str = " ") -> str:
    """Safely convert *value* to a lower-cased, stripped string.

    Handles:
    - None / missing          → ""
    - str                     → value.lower().strip()
    - list / tuple of objects → join with *separator*, then lower + strip
    - any other type          → str(value).lower().strip()

    Args:
        value:     The metadata value to normalize.
        separator: String used to join list/tuple elements (default: space).

    Returns:
        A lower-cased, whitespace-stripped string. Never raises.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value.lower().strip()
    if isinstance(value, (list, tuple)):
        return separator.join(str(v) for v in value if v is not None).lower().strip()
    # Fallback for int, float, bool, or any other type
    return str(value).lower().strip()


def coerce_to_list(value: Any) -> List[str]:
    """Safely convert *value* to a list of non-empty strings.

    Handles:
    - None                → []
    - list / tuple        → cast each element to str, drop empty
    - str that looks like a Python list repr (e.g. "['a', 'b']") → parse it
    - plain str           → [value] if non-empty, else []
    - other               → [str(value)] if non-empty, else []
    """
    if value is None:
        return []

    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if v is not None and str(v).strip()]

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []

        # Detect repr-like string: starts with "[" → try ast.literal_eval
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = ast.literal_eval(stripped)
                if isinstance(parsed, (list, tuple)):
                    return [str(v).strip() for v in parsed if str(v).strip()]
            except (ValueError, SyntaxError):
                pass  # fall through to treat as plain string

        return [stripped]

    # int, float, bool, etc.
    result = str(value).strip()
    return [result] if result else []


def normalize_breadcrumbs(value: Any) -> List[str]:
    """Parse breadcrumbs into a list of non-empty strings.

    Chroma stores breadcrumbs as the repr of a list, e.g.:
        "['Notion Root', 'Módulo', 'Sección']"

    This function handles that format as well as actual list objects, plain
    strings, None, and empty containers.
    """
    return coerce_to_list(value)


def breadcrumbs_to_str(value: Any, separator: str = " > ") -> str:
    """Return breadcrumbs as a single human-readable path string.

    Example: ['Root', 'Module', 'Section']  →  "Root > Module > Section"
    """
    parts = normalize_breadcrumbs(value)
    return separator.join(parts)


# ---------------------------------------------------------------------------
# Token-level helpers (used by rankers and keyword retriever)
# ---------------------------------------------------------------------------

_TOKEN_PATTERN = re.compile(r"[a-záéíóúüñ\w]+", re.IGNORECASE)


def tokenize_metadata(value: Any) -> set:
    """Convert a metadata value to a set of lower-cased tokens.

    Accepts any type — never raises.
    """
    text = coerce_to_str(value)
    return set(_TOKEN_PATTERN.findall(text))


# ---------------------------------------------------------------------------
# Stateless helper class (OOP façade over the module-level functions)
# ---------------------------------------------------------------------------

class MetadataNormalizer:
    """Stateless OOP façade over the normalisation functions.

    Prefer the module-level functions for simple use-cases; use this class
    when you need dependency injection or a single import point.
    """

    @staticmethod
    def to_str(value: Any, separator: str = " ") -> str:
        return coerce_to_str(value, separator)

    @staticmethod
    def to_list(value: Any) -> List[str]:
        return coerce_to_list(value)

    @staticmethod
    def breadcrumbs(value: Any) -> List[str]:
        return normalize_breadcrumbs(value)

    @staticmethod
    def breadcrumbs_str(value: Any, separator: str = " > ") -> str:
        return breadcrumbs_to_str(value, separator)

    @staticmethod
    def tokenize(value: Any) -> set:
        return tokenize_metadata(value)
