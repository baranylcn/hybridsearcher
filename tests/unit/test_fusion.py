import pytest

from hybridsearcher.fusion import rrf


def test_single_ranking_keeps_order():
    assert [key for key, _ in rrf([[3, 1, 2]])] == [3, 1, 2]


def test_scores_follow_the_formula():
    fused = dict(rrf([["a", "b"], ["b", "a"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_document_found_by_both_retrievers_wins():
    fused = rrf([["a", "x", "y"], ["z", "x", "w"]])
    assert fused[0][0] == "x"


def test_union_of_keys_is_returned():
    keys = {key for key, _ in rrf([["a", "b"], ["c"]])}
    assert keys == {"a", "b", "c"}


def test_ties_keep_first_seen_order():
    assert [key for key, _ in rrf([["a"], ["b"]])] == ["a", "b"]


def test_duplicate_inside_a_ranking_counts_once_at_best_position():
    fused = dict(rrf([["a", "a", "b"]], k=10))
    assert fused["a"] == pytest.approx(1 / 11)
    assert fused["b"] == pytest.approx(1 / 12)


def test_empty_input():
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_k_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        rrf([["a"]], k=0)
