"""Ranking metrics for one user's recommendation list with binary relevance."""

from collections.abc import Collection, Sequence

import numpy as np


def precision_at_k(ranked: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Share of the k slots filled with relevant items. The denominator is always k."""
    return _hits(ranked, relevant, k).sum() / k


def recall_at_k(ranked: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Share of the user's relevant items that appear in the top k."""
    return _hits(ranked, relevant, k).sum() / len(relevant)


def ndcg_at_k(ranked: Sequence[int], relevant: Collection[int], k: int) -> float:
    """DCG of the top k over the ideal DCG; a hit at rank r gains 1 / log2(r + 1)."""
    hits = _hits(ranked, relevant, k)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits * discounts[: len(hits)]).sum()
    ideal = discounts[: min(k, len(relevant))].sum()
    return dcg / ideal


def _hits(ranked: Sequence[int], relevant: Collection[int], k: int) -> np.ndarray:
    if k < 1:
        raise ValueError("k must be at least 1")
    if not relevant:
        raise ValueError("metrics are undefined for a user with no relevant items")
    return np.array([item in relevant for item in ranked[:k]], dtype=float)
