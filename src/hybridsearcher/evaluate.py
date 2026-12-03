"""Retrieval metrics and a helper to compare search modes on labelled queries."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field

Judgments = Mapping[str, "Collection[str] | Mapping[str, float]"]


def _grades(relevant: Collection[str] | Mapping[str, float]) -> dict[str, float]:
    """Relevance grades by document id; a plain collection means grade 1 for each id."""
    if isinstance(relevant, Mapping):
        return {doc_id: float(grade) for doc_id, grade in relevant.items() if grade > 0}
    return dict.fromkeys(relevant, 1.0)


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Share of the relevant documents found in the top ``k``."""
    if not relevant:
        raise ValueError("a query needs at least one relevant document")
    return len(set(ranked[:k]) & set(relevant)) / len(set(relevant))


def ndcg_at_k(ranked: Sequence[str], grades: Mapping[str, float], k: int) -> float:
    """Normalized discounted cumulative gain at ``k`` with graded relevance."""
    if not grades:
        raise ValueError("a query needs at least one relevant document")
    gain = sum(
        grades.get(doc_id, 0.0) / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked[:k], start=1)
    )
    ideal = sum(
        grade / math.log2(rank + 1)
        for rank, grade in enumerate(sorted(grades.values(), reverse=True)[:k], start=1)
    )
    return gain / ideal


def reciprocal_rank(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """``1 / rank`` of the first relevant document within the top ``k``, else 0."""
    wanted = set(relevant)
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in wanted:
            return 1.0 / rank
    return 0.0


@dataclass(frozen=True, slots=True)
class Metrics:
    """Mean scores over all queries: recall@k, nDCG@k and MRR@k."""

    recall: float
    ndcg: float
    mrr: float


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Scores per search mode for one set of judged queries."""

    k: int
    queries: int
    scores: dict[str, Metrics] = field(default_factory=dict)

    def __str__(self) -> str:
        noun = "query" if self.queries == 1 else "queries"
        lines = [
            f"{self.queries} {noun}, k={self.k}",
            f"{'mode':<10}{'recall@' + str(self.k):>12}{'ndcg@' + str(self.k):>12}"
            f"{'mrr@' + str(self.k):>12}",
        ]
        lines += [
            f"{mode:<10}{m.recall:>12.3f}{m.ndcg:>12.3f}{m.mrr:>12.3f}"
            for mode, m in self.scores.items()
        ]
        return "\n".join(lines)


def evaluate(
    search: Callable[[str, str], Sequence[str]],
    judgments: Judgments,
    modes: Sequence[str],
    k: int = 10,
) -> Evaluation:
    """Score ``search(query, mode) -> ranked ids`` on judged queries, once per mode.

    ``judgments`` maps each query to its relevant document ids, or to ``{id: grade}``
    for graded relevance.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if not judgments:
        raise ValueError("judgments are empty")
    graded = {query: _grades(relevant) for query, relevant in judgments.items()}
    for query, grades in graded.items():
        if not grades:
            raise ValueError(f"query {query!r} has no relevant documents")
    scores: dict[str, Metrics] = {}
    for mode in modes:
        recalls, ndcgs, rrs = [], [], []
        for query, grades in graded.items():
            ranked = search(query, mode)
            recalls.append(recall_at_k(ranked, list(grades), k))
            ndcgs.append(ndcg_at_k(ranked, grades, k))
            rrs.append(reciprocal_rank(ranked, list(grades), k))
        count = len(graded)
        scores[mode] = Metrics(sum(recalls) / count, sum(ndcgs) / count, sum(rrs) / count)
    return Evaluation(k=k, queries=len(graded), scores=scores)
