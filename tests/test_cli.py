"""End-to-end run of the CLI on synthetic ratings written in the u.data layout."""

import json

import pytest

from movielens_recommender import tuning
from movielens_recommender.cli import main
from tests.conftest import make_synthetic_ratings

SMALL_GRIDS = {
    "popularity": {"min_rating": [1, 4]},
    "item_knn": {"k": [5, 10], "shrink": [0.0], "min_rating": [4]},
    "als": {"factors": [4], "reg": [1.0], "alpha": [1.0, 10.0], "min_rating": [4]},
}


@pytest.fixture
def data_dir(tmp_path):
    ratings = make_synthetic_ratings()
    ratings.to_csv(tmp_path / "u.data", sep="\t", header=False, index=False)
    titles = "".join(f"{item}|Synthetic film {item}|x\n" for item in sorted(ratings["item_id"].unique()))
    (tmp_path / "u.item").write_text(titles, encoding="latin-1")
    return tmp_path


@pytest.mark.parametrize("split", ["per-user", "global"])
def test_tune_then_evaluate_writes_results(split, data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, "GRIDS", SMALL_GRIDS)
    results = tmp_path / "results"
    common = ["--data-dir", str(data_dir), "--results-dir", str(results)]

    main([*common, "tune", "--split", split])
    best = json.loads((results / f"best_params_{split}.json").read_text())
    assert set(best) == {"popularity", "item_knn", "als"}

    params = str(results / f"best_params_{split}.json")
    main([*common, "evaluate", "--split", split, "--k", "5", "10", "--params", params])
    metrics = json.loads((results / f"metrics_{split}.json").read_text())
    assert metrics["params"] == best
    for model in ("popularity", "item_knn", "als"):
        for name in ("precision@5", "recall@10", "ndcg@10"):
            assert 0.0 <= metrics["metrics"][model][name]["mean"] <= 1.0
    assert (results / f"metrics_{split}.md").read_text().startswith("| model |")
    assert (results / f"metrics_{split}.png").stat().st_size > 0


def test_recommend_prints_titles_the_user_has_not_rated(data_dir, capsys):
    main(["--data-dir", str(data_dir), "recommend", "--user", "1", "--model", "item_knn", "--n", "5"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 5
    rated = set(make_synthetic_ratings().query("user_id == 1")["item_id"])
    recommended = {int(line.rsplit(" ", 1)[1]) for line in lines}
    assert recommended.isdisjoint(rated)


def test_recommend_rejects_unknown_user(data_dir):
    with pytest.raises(SystemExit, match="user 999"):
        main(["--data-dir", str(data_dir), "recommend", "--user", "999"])
