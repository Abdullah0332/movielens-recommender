"""Shared fixtures. All ratings used in the tests are synthetic."""

import numpy as np
import pandas as pd
import pytest


def make_synthetic_ratings(n_users: int = 40, n_items: int = 30, seed: int = 0) -> pd.DataFrame:
    """Synthetic ratings with two taste groups, in the column layout of u.data."""
    rng = np.random.default_rng(seed)
    rows = []
    for user in range(1, n_users + 1):
        own_group = (user - 1) * 2 // n_users
        items = rng.choice(np.arange(1, n_items + 1), size=15, replace=False)
        for step, item in enumerate(items):
            in_group = (item - 1) * 2 // n_items == own_group
            rating = rng.choice([4, 5]) if in_group else rng.choice([1, 2, 3])
            # Rating sessions of different users overlap in time, as they do in MovieLens.
            rows.append((user, int(item), int(rating), 1_000_000 + step * 100 + user))
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])


@pytest.fixture
def synthetic_ratings() -> pd.DataFrame:
    return make_synthetic_ratings()


@pytest.fixture
def block_matrix() -> np.ndarray:
    """Two 3 x 3 blocks of ratings, each with one cell removed as the obvious recommendation."""
    matrix = np.zeros((6, 6))
    matrix[:3, :3] = 5
    matrix[3:, 3:] = 5
    matrix[0, 2] = 0
    matrix[3, 5] = 0
    return matrix
