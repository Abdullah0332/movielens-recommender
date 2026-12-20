"""Offline top-k evaluation against the items each test user rated highly."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from movielens_recommender.metrics import ndcg_at_k, precision_at_k, recall_at_k

METRICS = {"precision": precision_at_k, "recall": recall_at_k, "ndcg": ndcg_at_k}


@dataclass
class EvalData:
    """Train ratings as a dense matrix plus the held-out relevant items per user."""

    train_matrix: np.ndarray  # 0 = not rated in train
    relevant: dict[int, set[int]]  # keyed by matrix row, not by MovieLens user id
    user_ids: np.ndarray
    item_ids: np.ndarray
    stats: dict[str, int]


def build_eval_data(
    train: pd.DataFrame, test: pd.DataFrame, relevance_threshold: int = 4
) -> EvalData:
    """Index users and items from train; test ratings on unseen users or items are dropped."""
    user_ids = np.sort(train["user_id"].unique())
    item_ids = np.sort(train["item_id"].unique())
    user_index = pd.Series(np.arange(len(user_ids)), index=user_ids)
    item_index = pd.Series(np.arange(len(item_ids)), index=item_ids)

    train_matrix = np.zeros((len(user_ids), len(item_ids)))
    train_matrix[user_index[train["user_id"]], item_index[train["item_id"]]] = train["rating"]

    known_user = test["user_id"].isin(user_ids)
    known_item = test["item_id"].isin(item_ids)
    usable = test[known_user & known_item]
    liked = usable[usable["rating"] >= relevance_threshold]
    relevant: dict[int, set[int]] = {}
    for user, item in zip(user_index[liked["user_id"]], item_index[liked["item_id"]]):
        relevant.setdefault(int(user), set()).add(int(item))

    stats = {
        "train_ratings": len(train),
        "test_ratings": len(test),
        "train_users": len(user_ids),
        "train_items": len(item_ids),
        "test_users": int(test["user_id"].nunique()),
        "test_users_not_in_train": int(test.loc[~known_user, "user_id"].nunique()),
        "test_ratings_from_users_not_in_train": int((~known_user).sum()),
        "test_ratings_on_items_not_in_train": int((known_user & ~known_item).sum()),
        "evaluated_users": len(relevant),
    }
    return EvalData(train_matrix, relevant, user_ids, item_ids, stats)


def recommend(model, train_matrix: np.ndarray, users: np.ndarray, n: int) -> np.ndarray:
    """Top-n item indices per user, never including items the user rated in train."""
    scores = model.score(users).astype(float)
    scores[train_matrix[users] > 0] = -np.inf
    # A stable sort on the negated scores breaks ties by item index, so results are reproducible.
    return np.argsort(-scores, axis=1, kind="stable")[:, :n]


def evaluate(model, data: EvalData, ks: list[int]) -> dict[str, np.ndarray]:
    """Per-user metric values keyed like 'ndcg@10', for users with a relevant test item."""
    if not data.relevant:
        raise ValueError("no test user has a relevant item among the users and items seen in train")
    users = np.array(sorted(data.relevant))
    top_items = recommend(model, data.train_matrix, users, max(ks))
    per_user: dict[str, np.ndarray] = {}
    for name, metric in METRICS.items():
        for k in ks:
            per_user[f"{name}@{k}"] = np.array(
                [metric(ranked, data.relevant[user], k) for user, ranked in zip(users, top_items)]
            )
    return per_user


def summarise(values: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """Mean over users with a 95% percentile-bootstrap interval (users resampled)."""
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot_means = values[samples].mean(axis=1)
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return {"mean": float(values.mean()), "ci_low": float(low), "ci_high": float(high)}
