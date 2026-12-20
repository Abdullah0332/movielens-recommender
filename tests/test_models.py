import numpy as np
import pytest

from movielens_recommender.models import ImplicitALS, ItemKNN, Popularity
from movielens_recommender.models.als import _solve


def test_popularity_ranks_by_interaction_count():
    ratings = np.array([[5, 0, 1], [4, 0, 2], [3, 5, 0]])
    model = Popularity().fit(ratings)
    assert model.score(np.array([0, 1])).tolist() == [[3, 1, 2], [3, 1, 2]]


def test_popularity_min_rating_ignores_low_ratings():
    ratings = np.array([[5, 0, 1], [4, 0, 2], [3, 5, 0]])
    model = Popularity(min_rating=4).fit(ratings)
    assert model.score(np.array([2])).tolist() == [[2, 1, 0]]


def test_item_knn_scores_items_from_the_users_own_block_highest(block_matrix):
    model = ItemKNN(k=3, shrink=0.0).fit(block_matrix)
    scores = model.score(np.array([0, 3]))
    assert scores[0, 2] > scores[0, 3:].max()
    assert scores[1, 5] > scores[1, :3].max()


def test_item_knn_similarity_is_cosine_without_shrinkage():
    ratings = np.array([[5, 3, 0], [4, 0, 2], [0, 1, 1]])
    model = ItemKNN(k=3, shrink=0.0).fit(ratings)
    # Items 0 and 1 share one user; each has two users: 1 / (sqrt(2) * sqrt(2)).
    assert model.similarity_[0, 1] == pytest.approx(0.5)
    assert np.allclose(np.diag(model.similarity_), 0.0)


def test_item_knn_keeps_at_most_k_neighbours(synthetic_ratings):
    matrix = synthetic_ratings.pivot(index="user_id", columns="item_id", values="rating")
    model = ItemKNN(k=5, shrink=1.0).fit(matrix.fillna(0).to_numpy())
    assert ((model.similarity_ > 0).sum(axis=1) <= 5).all()


def test_als_loss_never_increases(block_matrix):
    model = ImplicitALS(factors=2, reg=0.1, alpha=1.0, iterations=10).fit(block_matrix)
    losses = np.array(model.loss_history_)
    assert (np.diff(losses) <= 1e-9).all()
    assert losses[-1] < losses[0]


def test_als_recovers_block_structure(block_matrix):
    model = ImplicitALS(factors=2, reg=0.1, alpha=1.0, iterations=20).fit(block_matrix)
    scores = model.score(np.arange(6))
    assert scores[0, 2] > scores[0, 3:].max()
    assert scores[3, 5] > scores[3, :3].max()


def test_als_is_deterministic_for_a_fixed_seed(block_matrix):
    first = ImplicitALS(factors=2, iterations=3, seed=7).fit(block_matrix)
    second = ImplicitALS(factors=2, iterations=3, seed=7).fit(block_matrix)
    assert np.array_equal(first.user_factors_, second.user_factors_)


def test_als_row_solver_matches_weighted_least_squares():
    rng = np.random.default_rng(0)
    fixed = rng.normal(size=(5, 2))
    extra = np.array([[0.0, 3.0, 0.0, 1.5, 0.0]])
    reg = 0.5
    confidence = np.diag(1.0 + extra[0])
    preference = (extra[0] > 0).astype(float)
    expected = np.linalg.solve(
        fixed.T @ confidence @ fixed + reg * np.eye(2), fixed.T @ confidence @ preference
    )
    assert np.allclose(_solve(fixed, extra, reg)[0], expected)


def test_als_gives_zero_vector_to_rows_without_interactions():
    ratings = np.array([[5.0, 4.0], [0.0, 0.0]])
    model = ImplicitALS(factors=2, iterations=2).fit(ratings)
    assert np.array_equal(model.user_factors_[1], np.zeros(2))
