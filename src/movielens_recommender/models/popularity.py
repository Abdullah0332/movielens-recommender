"""Non-personalised baseline: rank items by how many users rated them."""

import numpy as np


class Popularity:
    def __init__(self, min_rating: int = 1):
        self.min_rating = min_rating

    def fit(self, ratings: np.ndarray) -> "Popularity":
        self.item_counts_ = (ratings >= self.min_rating).sum(axis=0).astype(float)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.tile(self.item_counts_, (len(users), 1))
