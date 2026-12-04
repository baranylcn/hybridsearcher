"""Lexical (BM25) retrieval over the FTS5 index."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

from hybridsearcher.store import Store

# FTS5 scores every document that matches any query term, so a query containing "the" or
# "is" touches nearly the whole index. On large indexes such terms are dropped from the
# query when other terms remain: their BM25 weight is low anyway, and on a synthetic
# 50,000-document index this cut lexical latency from about 200 ms to about 20 ms.
# Terms of languages indexed as syllables or character bigrams (Vietnamese, Thai, ...) are
# exempt: there the frequent terms carry meaning and pruning them measurably hurt ranking.
PRUNE_MIN_DOCS = 10_000
PRUNE_DF_FRACTION = 0.2


def build_match(terms: Sequence[str]) -> str | None:
    """Turn analyzed query terms into an FTS5 OR query, or None when there are none.

    Every term is quoted, so FTS5 operators and punctuation in user input stay inert.
    """
    unique = dict.fromkeys(terms)
    if not unique:
        return None
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in unique)


def prune_frequent_terms(
    store: Store, terms: Sequence[str], keep: Collection[str] = ()
) -> list[str]:
    """Drop terms found in over ``PRUNE_DF_FRACTION`` of the documents, on large indexes.

    Terms in ``keep`` are never dropped. Otherwise the rarest term is always kept, so a
    query made only of frequent words still works.
    """
    unique = list(dict.fromkeys(terms))
    total = store.count()
    if total < PRUNE_MIN_DOCS or len(unique) < 2:
        return unique
    candidates = [term for term in unique if term not in keep]
    if not candidates:
        return unique
    frequency = store.document_frequencies(candidates)
    limit = PRUNE_DF_FRACTION * total
    kept = [term for term in unique if term in keep or frequency[term] <= limit]
    return kept or [min(candidates, key=lambda term: frequency[term])]


def search(
    store: Store,
    terms: Sequence[str],
    limit: int,
    condition: str = "1",
    params: Sequence[Any] = (),
    keep: Collection[str] = (),
) -> list[tuple[int, float]]:
    """BM25 search for analyzed terms. Returns ``(rowid, score)`` best-first.

    ``keep`` lists terms that must survive pruning of frequent terms.
    """
    match = build_match(prune_frequent_terms(store, terms, keep))
    if match is None:
        return []
    return store.fts_search(match, limit, condition, params)
