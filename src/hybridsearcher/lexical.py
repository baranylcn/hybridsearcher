"""Lexical (BM25) retrieval over the FTS5 index."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from hybridsearcher.store import Store


def build_match(terms: Sequence[str]) -> str | None:
    """Turn analyzed query terms into an FTS5 OR query, or None when there are none.

    Every term is quoted, so FTS5 operators and punctuation in user input stay inert.
    """
    unique = dict.fromkeys(terms)
    if not unique:
        return None
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in unique)


def search(
    store: Store,
    terms: Sequence[str],
    limit: int,
    condition: str = "1",
    params: Sequence[Any] = (),
) -> list[tuple[int, float]]:
    """BM25 search for analyzed terms. Returns ``(rowid, score)`` best-first."""
    match = build_match(terms)
    if match is None:
        return []
    return store.fts_search(match, limit, condition, params)
