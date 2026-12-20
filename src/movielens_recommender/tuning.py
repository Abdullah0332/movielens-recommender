"""Grid search on a validation split carved out of the training data; the test set is not used."""

from itertools import product

import pandas as pd

from movielens_recommender.evaluate import build_eval_data, evaluate
from movielens_recommender.models import ImplicitALS, ItemKNN, Popularity
from movielens_recommender.split import SPLITS

MODELS = {"popularity": Popularity, "item_knn": ItemKNN, "als": ImplicitALS}

GRIDS = {
    "popularity": {"min_rating": [1, 4]},
    "item_knn": {"k": [20, 50, 100, 200], "shrink": [0.0, 10.0, 50.0], "min_rating": [1, 4]},
    "als": {
        "factors": [16, 32, 64],
        "reg": [1.0, 10.0, 50.0],
        "alpha": [1.0, 10.0, 40.0],
        "min_rating": [1, 4],
    },
}


def grid_search(
    train: pd.DataFrame,
    split_name: str,
    select_on: str = "ndcg@10",
    grids: dict[str, dict[str, list]] | None = None,
) -> dict[str, dict]:
    """Return {model name: {"params": best params, "validation": score, "trials": [...]}}."""
    grids = GRIDS if grids is None else grids
    inner_train, validation = SPLITS[split_name](train)
    data = build_eval_data(inner_train, validation)
    k = int(select_on.split("@")[1])

    results = {}
    for name, grid in grids.items():
        trials = []
        for values in product(*grid.values()):
            params = dict(zip(grid.keys(), values))
            model = MODELS[name](**params).fit(data.train_matrix)
            score = float(evaluate(model, data, [k])[select_on].mean())
            trials.append({"params": params, select_on: score})
        best = max(trials, key=lambda trial: trial[select_on])
        results[name] = {"params": best["params"], "validation": best[select_on], "trials": trials}
    return results
