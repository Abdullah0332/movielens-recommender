"""Command line entry point: tune, evaluate and recommend."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from movielens_recommender.data import DEFAULT_DATA_DIR, load_ratings, load_titles
from movielens_recommender.evaluate import build_eval_data, evaluate, recommend, summarise
from movielens_recommender.report import markdown_table, plot_metrics, write_json
from movielens_recommender.split import SPLITS
from movielens_recommender.tuning import MODELS, grid_search


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mlrec", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    commands = parser.add_subparsers(dest="command", required=True)

    tune = commands.add_parser("tune", help="grid search on a validation split of the train set")
    tune.add_argument("--split", choices=SPLITS, default="per-user")

    evaluate_cmd = commands.add_parser("evaluate", help="fit all models and score the test set")
    evaluate_cmd.add_argument("--split", choices=SPLITS, default="per-user")
    evaluate_cmd.add_argument("--k", type=int, nargs="+", default=[5, 10, 20])
    evaluate_cmd.add_argument(
        "--params", type=Path, help="JSON written by 'tune'. Model defaults are used without it."
    )

    recommend_cmd = commands.add_parser("recommend", help="print top-n titles for one user")
    recommend_cmd.add_argument("--user", type=int, required=True, help="MovieLens user id")
    recommend_cmd.add_argument("--model", choices=MODELS, default="als")
    recommend_cmd.add_argument("--n", type=int, default=10)

    args = parser.parse_args(argv)
    ratings = load_ratings(args.data_dir / "u.data")
    if args.command == "tune":
        run_tune(ratings, args.split, args.results_dir)
    elif args.command == "evaluate":
        run_evaluate(ratings, args.split, args.k, args.params, args.results_dir)
    else:
        titles = load_titles(args.data_dir / "u.item")
        run_recommend(ratings, titles, args.user, args.model, args.n)


def run_tune(ratings, split_name: str, results_dir: Path) -> None:
    train, _ = SPLITS[split_name](ratings)
    started = time.perf_counter()
    results = grid_search(train, split_name)
    for name, result in results.items():
        print(f"{name}: validation ndcg@10 = {result['validation']:.4f} with {result['params']}")
    print(f"grid search took {time.perf_counter() - started:.0f} s")
    write_json(results, results_dir / f"tuning_{split_name}.json")
    write_json(
        {name: result["params"] for name, result in results.items()},
        results_dir / f"best_params_{split_name}.json",
    )


def run_evaluate(
    ratings, split_name: str, ks: list[int], params_path: Path | None, results_dir: Path
) -> None:
    train, test = SPLITS[split_name](ratings)
    data = build_eval_data(train, test)
    params = json.loads(params_path.read_text()) if params_path else {}

    summary = {}
    fit_seconds = {}
    for name, model_class in MODELS.items():
        started = time.perf_counter()
        model = model_class(**params.get(name, {})).fit(data.train_matrix)
        fit_seconds[name] = round(time.perf_counter() - started, 2)
        per_user = evaluate(model, data, ks)
        summary[name] = {metric: summarise(values) for metric, values in per_user.items()}

    table = markdown_table(summary)
    print(json.dumps(data.stats, indent=2))
    print(table)
    write_json(
        {
            "split": split_name,
            "params": {name: params.get(name, "defaults") for name in MODELS},
            "stats": data.stats,
            "fit_seconds": fit_seconds,
            "metrics": summary,
        },
        results_dir / f"metrics_{split_name}.json",
    )
    (results_dir / f"metrics_{split_name}.md").write_text(table)
    chart_k = 10 if 10 in ks else ks[0]
    plot_metrics(
        summary,
        chart_k,
        f"MovieLens 100K, {split_name} temporal split, {data.stats['evaluated_users']} users",
        results_dir / f"metrics_{split_name}.png",
    )


def run_recommend(ratings, titles: dict[int, str], user_id: int, model_name: str, n: int) -> None:
    # Fits on every rating: this command is a demo, not part of the evaluation.
    data = build_eval_data(ratings, ratings.iloc[:0])
    matches = np.flatnonzero(data.user_ids == user_id)
    if matches.size == 0:
        raise SystemExit(f"user {user_id} is not in the data")
    model = MODELS[model_name]().fit(data.train_matrix)
    top_items = recommend(model, data.train_matrix, matches, n)[0]
    for rank, item in enumerate(top_items, start=1):
        print(f"{rank:2d}. {titles[int(data.item_ids[item])]}")


if __name__ == "__main__":
    main()
