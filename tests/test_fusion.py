import pytest

from ledgerlens.retrieval.fusion import rrf


def test_rrf_scores_are_sums_of_reciprocal_ranks():
    fused = dict(rrf([["a", "b", "c"], ["b", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["d"] == pytest.approx(1 / 62)


def test_rrf_rewards_agreement_over_a_single_first_place():
    assert next(d for d, _ in rrf([["a", "b"], ["c", "b"]])) == "b"


def test_rrf_k_damps_the_gap_between_ranks():
    def gap(k):
        s = dict(rrf([["a", "b"]], k=k))
        return s["a"] / s["b"]
    assert gap(1) > gap(60) > 1


def test_rrf_ties_keep_first_seen_order():
    assert [d for d, _ in rrf([["a", "x"], ["b", "y"]])] == ["a", "b", "x", "y"]
