import numpy as np
import pandas as pd
import pytest

from movielens_recommender.evaluate import build_eval_data, evaluate, recommend, summarise
from movielens_recommender.models import ItemKNN, Popularity
from movielens_recommender.split import per_user_temporal_split


class OracleModel:
    """Scores exactly the held-out relevant items highest. Used to check the evaluator."""

    def __init__(self, relevant: dict[int, set[int]], n_items: int):
        self.relevant = relevant
        self.n_items = n_items

    def score(self, users: np.ndarray) -> np.ndarray:
        scores = np.zeros((len(users), self.n_items))
        for row, user in enumerate(users):
            scores[row, list(self.relevant[int(user)])] = 1.0
        return scores


def test_build_eval_data_drops_unknown_users_and_items():
    train = pd.DataFrame(
        {"user_id": [1, 1, 2], "item_id": [10, 11, 10], "rating": [5, 3, 4], "timestamp": [1, 2, 3]}
    )
    test = pd.DataFrame(
        {
            "user_id": [1, 2, 2, 3],
            "item_id": [12, 11, 10, 10],
            "rating": [5, 5, 2, 5],
            "timestamp": [4, 5, 6, 7],
        }
    )
    data = build_eval_data(train, test)
    assert data.train_matrix.tolist() == [[5, 3], [4, 0]]
    # User 3 and item 12 are unknown, user 2's rating of item 10 is below the threshold.
    assert data.relevant == {1: {1}}
    assert data.stats["test_users_not_in_train"] == 1
    assert data.stats["test_ratings_on_items_not_in_train"] == 1
    assert data.stats["evaluated_users"] == 1


def test_recommend_never_returns_training_items(synthetic_ratings):
    train, test = per_user_temporal_split(synthetic_ratings)
    data = build_eval_data(train, test)
    users = np.arange(data.train_matrix.shape[0])
    top = recommend(Popularity().fit(data.train_matrix), data.train_matrix, users, n=10)
    assert not np.take_along_axis(data.train_matrix, top, axis=1).any()


def test_oracle_model_gets_perfect_recall_and_ndcg(synthetic_ratings):
    train, test = per_user_temporal_split(synthetic_ratings)
    data = build_eval_data(train, test)
    oracle = OracleModel(data.relevant, data.train_matrix.shape[1])
    per_user = evaluate(oracle, data, ks=[10])
    assert np.allclose(per_user["recall@10"], 1.0)
    assert np.allclose(per_user["ndcg@10"], 1.0)


def test_personalised_model_beats_popularity_on_grouped_synthetic_data(synthetic_ratings):
    train, test = per_user_temporal_split(synthetic_ratings)
    data = build_eval_data(train, test)
    knn = evaluate(ItemKNN(k=10, min_rating=4).fit(data.train_matrix), data, ks=[5])
    pop = evaluate(Popularity().fit(data.train_matrix), data, ks=[5])
    assert knn["ndcg@5"].mean() > pop["ndcg@5"].mean()


def test_evaluate_fails_clearly_when_every_test_user_is_new():
    train = pd.DataFrame({"user_id": [1], "item_id": [10], "rating": [5], "timestamp": [1]})
    test = pd.DataFrame({"user_id": [2], "item_id": [10], "rating": [5], "timestamp": [2]})
    data = build_eval_data(train, test)
    with pytest.raises(ValueError, match="no test user"):
        evaluate(Popularity().fit(data.train_matrix), data, ks=[5])


def test_summarise_interval_contains_the_mean():
    values = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    summary = summarise(values)
    assert summary["mean"] == pytest.approx(0.5)
    assert summary["ci_low"] < 0.5 < summary["ci_high"]
