import math

import pytest

from hybridsearcher.evaluate import (
    evaluate,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k():
    assert recall_at_k(["a", "x", "b"], ["a", "b", "c"], 3) == pytest.approx(2 / 3)
    assert recall_at_k(["a", "x", "b"], ["a", "b", "c"], 1) == pytest.approx(1 / 3)
    assert recall_at_k([], ["a"], 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "y", "a"], ["a"], 10) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y", "a"], ["a"], 2) == 0.0
    assert reciprocal_rank(["a"], ["a"], 1) == 1.0


def test_ndcg_perfect_and_imperfect_rankings():
    assert ndcg_at_k(["a", "b"], {"a": 1.0, "b": 1.0}, 2) == pytest.approx(1.0)
    expected = (1 / math.log2(3)) / (1 / math.log2(2))
    assert ndcg_at_k(["x", "a"], {"a": 1.0}, 2) == pytest.approx(expected)
    assert ndcg_at_k(["x", "y"], {"a": 1.0}, 2) == 0.0


def test_ndcg_rewards_putting_the_better_grade_first():
    grades = {"great": 3.0, "ok": 1.0}
    best = ndcg_at_k(["great", "ok"], grades, 2)
    worse = ndcg_at_k(["ok", "great"], grades, 2)
    assert best == pytest.approx(1.0)
    assert worse < best


def test_metrics_need_at_least_one_relevant_document():
    with pytest.raises(ValueError, match="relevant"):
        recall_at_k(["a"], [], 3)
    with pytest.raises(ValueError, match="relevant"):
        ndcg_at_k(["a"], {}, 3)


def test_evaluate_averages_over_queries_and_modes():
    rankings = {
        ("q1", "good"): ["a", "b"],
        ("q2", "good"): ["c", "d"],
        ("q1", "bad"): ["x", "y"],
        ("q2", "bad"): ["x", "d"],
    }
    result = evaluate(
        lambda query, mode: rankings[(query, mode)],
        {"q1": ["a"], "q2": ["c", "d"]},
        ["good", "bad"],
        k=2,
    )
    assert result.queries == 2
    assert result.scores["good"].recall == pytest.approx(1.0)
    assert result.scores["good"].mrr == pytest.approx(1.0)
    assert result.scores["bad"].recall == pytest.approx((0 + 0.5) / 2)
    assert result.scores["bad"].mrr == pytest.approx((0 + 0.5) / 2)
    assert result.scores["good"].ndcg > result.scores["bad"].ndcg


def test_evaluate_accepts_graded_judgments():
    result = evaluate(lambda q, m: ["ok", "great"], {"q": {"great": 3, "ok": 1, "no": 0}}, ["m"])
    assert 0 < result.scores["m"].ndcg < 1
    assert result.scores["m"].recall == pytest.approx(1.0)


def test_evaluate_rejects_bad_input():
    with pytest.raises(ValueError, match="empty"):
        evaluate(lambda q, m: [], {}, ["m"])
    with pytest.raises(ValueError, match="no relevant"):
        evaluate(lambda q, m: [], {"q": []}, ["m"])
    with pytest.raises(ValueError, match="no relevant"):
        evaluate(lambda q, m: [], {"q": {"a": 0}}, ["m"])
    with pytest.raises(ValueError, match="k must"):
        evaluate(lambda q, m: [], {"q": ["a"]}, ["m"], k=0)


def test_evaluation_prints_a_table():
    result = evaluate(lambda q, m: ["a"], {"q": ["a"]}, ["lexical", "hybrid"], k=5)
    text = str(result)
    assert "1 query, k=5" in text
    assert "recall@5" in text
    assert "lexical" in text
    assert "hybrid" in text
    assert "1.000" in text
