"""Implicit-feedback matrix factorisation trained with ALS (Hu, Koren and Volinsky, ICDM 2008)."""

import numpy as np


class ImplicitALS:
    def __init__(
        self,
        factors: int = 32,
        reg: float = 10.0,
        alpha: float = 10.0,
        iterations: int = 15,
        min_rating: int = 1,
        seed: int = 0,
    ):
        self.factors = factors
        self.reg = reg
        self.alpha = alpha
        self.iterations = iterations
        self.min_rating = min_rating
        self.seed = seed

    def fit(self, ratings: np.ndarray) -> "ImplicitALS":
        # extra_confidence holds c_ui - 1: zero for missing entries, alpha * rating otherwise.
        extra_confidence = np.where(ratings >= self.min_rating, self.alpha * ratings, 0.0)
        rng = np.random.default_rng(self.seed)
        n_users, n_items = ratings.shape
        self.user_factors_ = rng.normal(scale=0.01, size=(n_users, self.factors))
        self.item_factors_ = rng.normal(scale=0.01, size=(n_items, self.factors))

        self.loss_history_ = []
        for _ in range(self.iterations):
            self.user_factors_ = _solve(self.item_factors_, extra_confidence, self.reg)
            self.item_factors_ = _solve(self.user_factors_, extra_confidence.T, self.reg)
            self.loss_history_.append(self._loss(extra_confidence))
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.user_factors_[users] @ self.item_factors_.T

    def _loss(self, extra_confidence: np.ndarray) -> float:
        preference = (extra_confidence > 0).astype(float)
        errors = preference - self.user_factors_ @ self.item_factors_.T
        penalty = (self.user_factors_**2).sum() + (self.item_factors_**2).sum()
        return float(((1.0 + extra_confidence) * errors**2).sum() + self.reg * penalty)


def _solve(fixed: np.ndarray, extra_confidence: np.ndarray, reg: float) -> np.ndarray:
    # F^T C F is built as F^T F + F_obs^T (C - I) F_obs, so a row only touches its observed entries.
    n_factors = fixed.shape[1]
    base = fixed.T @ fixed + reg * np.eye(n_factors)
    solved = np.zeros((extra_confidence.shape[0], n_factors))
    for row, extra in enumerate(extra_confidence):
        observed = np.flatnonzero(extra)
        if observed.size == 0:
            continue
        vectors = fixed[observed]
        weights = extra[observed]
        lhs = base + (vectors.T * weights) @ vectors
        rhs = vectors.T @ (1.0 + weights)
        solved[row] = np.linalg.solve(lhs, rhs)
    return solved
