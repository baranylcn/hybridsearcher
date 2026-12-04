"""Rank fusion. Pure functions, no I/O."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from typing import TypeVar

K = TypeVar("K", bound=Hashable)


def rrf(
    rankings: Iterable[Sequence[K]], k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[K, float]]:
    """Reciprocal Rank Fusion.

    Each ranking lists keys best-first. A key's score is the sum over rankings of
    ``weight / (k + rank)`` with 1-based ranks; a key repeated inside one ranking only
    counts at its best position. ``weights`` holds one factor per ranking, all 1 by
    default. Returns ``(key, score)`` best-first. Ties keep the order in which keys were
    first seen, so results are deterministic.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    rankings = list(rankings)
    if weights is None:
        weights = [1.0] * len(rankings)
    elif len(weights) != len(rankings):
        raise ValueError("weights needs one value per ranking")
    scores: dict[K, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        seen: set[K] = set()
        rank = 0
        for key in ranking:
            if key in seen:
                continue
            seen.add(key)
            rank += 1
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
