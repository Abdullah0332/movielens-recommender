"""Item-based collaborative filtering with cosine similarity."""

import numpy as np


class ItemKNN:
    """Scores an item by its similarity to the user's items, keeping k neighbours per item."""

    def __init__(self, k: int = 50, shrink: float = 10.0, min_rating: int = 1):
        self.k = k
        # Added to the cosine denominator to damp similarities that rest on few co-ratings.
        self.shrink = shrink
        self.min_rating = min_rating

    def fit(self, ratings: np.ndarray) -> "ItemKNN":
        interactions = (ratings >= self.min_rating).astype(float)
        co_counts = interactions.T @ interactions
        norms = np.sqrt(np.diag(co_counts))
        similarity = co_counts / (np.outer(norms, norms) + self.shrink + 1e-12)
        np.fill_diagonal(similarity, 0.0)

        n_items = similarity.shape[0]
        if self.k < n_items:
            drop = np.argpartition(similarity, n_items - self.k, axis=1)[:, : n_items - self.k]
            np.put_along_axis(similarity, drop, 0.0, axis=1)

        self.interactions_ = interactions
        self.similarity_ = similarity
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        # Row i of similarity_ holds only i's own neighbours, hence the transpose.
        return self.interactions_[users] @ self.similarity_.T
