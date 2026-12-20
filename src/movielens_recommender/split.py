"""Temporal train/test splits."""

import numpy as np
import pandas as pd


def per_user_temporal_split(
    ratings: pd.DataFrame, test_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each user's most recent ratings, always keeping at least one in train."""
    _check_fraction(test_fraction)
    ordered = ratings.sort_values(["user_id", "timestamp", "item_id"], kind="stable")
    position = ordered.groupby("user_id").cumcount()
    count = ordered.groupby("user_id")["item_id"].transform("size")
    n_test = np.minimum(np.ceil(count * test_fraction), count - 1)
    in_test = position >= count - n_test
    return ordered[~in_test], ordered[in_test]


def global_temporal_split(
    ratings: pd.DataFrame, test_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split at one timestamp; ratings that share the cutoff timestamp go to test."""
    _check_fraction(test_fraction)
    cutoff = np.quantile(ratings["timestamp"].to_numpy(), 1 - test_fraction, method="lower")
    in_test = ratings["timestamp"] >= cutoff
    return ratings[~in_test], ratings[in_test]


SPLITS = {"per-user": per_user_temporal_split, "global": global_temporal_split}


def _check_fraction(test_fraction: float) -> None:
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be between 0 and 1, got {test_fraction}")
