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


def test_weights_scale_each_rankings_contribution():
    fused = dict(rrf([["a"], ["a", "b"]], k=60, weights=[2.0, 0.5]))
    assert fused["a"] == pytest.approx(2 / 61 + 0.5 / 61)
    assert fused["b"] == pytest.approx(0.5 / 62)


def test_a_heavier_ranking_decides_the_order():
    assert [key for key, _ in rrf([["a", "b"], ["b", "a"]], weights=[1, 3])] == ["b", "a"]
    assert [key for key, _ in rrf([["a", "b"], ["b", "a"]], weights=[3, 1])] == ["a", "b"]


def test_default_weights_match_equal_weights():
    rankings = [["a", "b", "c"], ["c", "a"]]
    assert rrf(rankings) == rrf(rankings, weights=[1, 1])


def test_weights_need_one_value_per_ranking():
    with pytest.raises(ValueError, match="one value per ranking"):
        rrf([["a"], ["b"]], weights=[1])
