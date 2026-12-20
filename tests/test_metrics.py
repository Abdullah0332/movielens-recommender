import math

import pytest

from movielens_recommender.metrics import ndcg_at_k, precision_at_k, recall_at_k

RANKED = [10, 20, 30, 40, 50]


def test_precision_counts_hits_over_k():
    assert precision_at_k(RANKED, {10, 30, 99}, k=5) == pytest.approx(2 / 5)
    assert precision_at_k(RANKED, {10, 30, 99}, k=2) == pytest.approx(1 / 2)


def test_precision_denominator_stays_k_for_short_lists():
    assert precision_at_k([10], {10}, k=5) == pytest.approx(1 / 5)


def test_recall_counts_hits_over_relevant():
    assert recall_at_k(RANKED, {10, 30, 99}, k=5) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, {50}, k=4) == 0.0


def test_ndcg_matches_hand_computation():
    # Hits at ranks 1 and 3, three relevant items in total.
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    ideal = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, {10, 30, 99}, k=5) == pytest.approx(dcg / ideal)


def test_ndcg_is_one_for_a_perfect_list_and_rewards_earlier_hits():
    assert ndcg_at_k(RANKED, {10, 20}, k=5) == pytest.approx(1.0)
    assert ndcg_at_k(RANKED, {10}, k=5) > ndcg_at_k(RANKED, {50}, k=5)


def test_ndcg_ideal_is_capped_at_k():
    # Seven relevant items but only two slots: filling both is a perfect score.
    assert ndcg_at_k(RANKED, {10, 20, 1, 2, 3, 4, 5}, k=2) == pytest.approx(1.0)


def test_empty_relevant_set_is_rejected():
    with pytest.raises(ValueError):
        precision_at_k(RANKED, set(), k=5)
