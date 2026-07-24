from __future__ import annotations

import re
from typing import List

_TOKEN_PATTERN = re.compile(r"[a-záéíóúüñ\w]+", re.IGNORECASE)


def tokenize(text: str) -> List[str]:
    """Tokenize a string into a list of lowercase alphanumeric words."""
    if not text:
        return []
    return _TOKEN_PATTERN.findall(text.lower())


def jaccard_token_similarity(text_a: str, text_b: str) -> float:
    """Compute Jaccard token similarity between two strings, ignoring punctuation."""
    tokens_a = set(tokenize(text_a))
    tokens_b = set(tokenize(text_b))

    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0

    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)
