# movielens-recommender

Three recommenders for MovieLens 100K, written in NumPy without a recommender library: a popularity baseline, item-based collaborative filtering (cosine similarity, top-k neighbours) and matrix factorisation for implicit feedback trained with alternating least squares (ALS). Each model ranks the films a user has not rated yet, and the ranking is scored with precision@k, recall@k and NDCG@k against the films the user rated 4 or 5 later on.

The project exists to compare the models under a temporal evaluation. A random train/test split lets a model learn from ratings made after the ones it is tested on. Here the data is split by time, in two ways, and the two splits give different answers (see [Results](#results)).

## How it works

```
scripts/download_data.py      data/raw/u.data, u.item  (checksum verified)
            |
        split.py              per-user or global temporal split -> train, test
            |
        tuning.py             splits train again -> grid search on validation NDCG@10
            |
        models/               Popularity, ItemKNN, ImplicitALS: fit(matrix), score(users)
            |
        evaluate.py           mask train items, take top k, per-user metrics, bootstrap CI
            |
        report.py             results/*.json, *.md, *.png
```

The code is in `src/movielens_recommender/`.

### Splits (`split.py`)

- `per-user`: the most recent 20% of each user's ratings go to test. Every user is in both sets.
- `global`: one cutoff in time. The earliest 80% of all ratings are train and the rest are test, so no training rating is newer than any test rating.

### Models (`models/`)

All three take a dense user x item matrix of ratings with 0 for "not rated". Each has a `min_rating` setting that decides which ratings count as an interaction.

- `Popularity` ranks items by the number of interactions. Every user gets the same list, minus what they have already rated.
- `ItemKNN` computes `S = X^T X / (|x_i| |x_j| + shrink)` on the binary interaction matrix, keeps the `k` largest entries per row, and scores a candidate item by summing its similarity to the items the user interacted with.
- `ImplicitALS` follows Hu, Koren and Volinsky (2008). It minimises `sum c_ui (p_ui - x_u . y_i)^2 + reg (|X|^2 + |Y|^2)` over all user-item pairs, where `p_ui` is 1 for an interaction and `c_ui = 1 + alpha * rating`. With the item vectors fixed, each user vector has a closed-form solution, and the other way round. The solver uses `Y^T C_u Y = Y^T Y + Y_obs^T (C_u - I) Y_obs`, so the work per user only touches the items that user rated.

### Evaluation (`evaluate.py`, `metrics.py`)

- A test item is relevant if the user rated it 4 or 5.
- Items the user rated in train are removed from the ranking. Ties are broken by item index.
- Test ratings by users or on items that are not in train are dropped and counted. None of these models can score them.
- Only users with at least one relevant test item are scored. Metrics are averaged over those users.
- NDCG uses binary gains. The ideal list has `min(k, number of relevant items)` hits at the top.
- The interval next to each mean is a 95% percentile bootstrap over users (1000 resamples, fixed seed).

### Tuning (`tuning.py`)

The training set is split again with the same rule. Each grid point is fitted on the inner train part and scored on the validation part, and the setting with the best validation NDCG@10 is refitted on the full training set. The test set is not used for any choice.

## How to run

Tested with Python 3.13.9 on macOS. No API keys or accounts are needed.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Download MovieLens 100K (about 5 MB) into data/raw/
.venv/bin/python scripts/download_data.py

# Grid search on the validation split, writes results/best_params_<split>.json
.venv/bin/mlrec tune --split per-user
.venv/bin/mlrec tune --split global

# Fit with the tuned settings and score the test set
.venv/bin/mlrec evaluate --split per-user --params results/best_params_per-user.json
.venv/bin/mlrec evaluate --split global --params results/best_params_global.json

# Top films for one user (model defaults, fitted on all ratings)
.venv/bin/mlrec recommend --user 1 --model als --n 5
```

The dataset comes from `https://files.grouplens.org/datasets/movielens/ml-100k.zip`. The download script checks the MD5 that GroupLens publishes next to the archive and extracts only `u.data` and `u.item`. The data is git-ignored. The GroupLens licence does not allow redistribution without permission, so this repository contains no ratings, not even a sample.

## Tests

```bash
.venv/bin/pytest -q
```

39 tests, which pass in under a second on an Apple laptop. They cover the metrics against hand-computed values, both splits, each model on small matrices where the right answer is obvious, the ALS row solver against the plain normal equations, the ALS loss decreasing at every iteration, the evaluator with an oracle model, the download with a faked archive, and one end-to-end run of the CLI.

The tests never download anything. Where they need ratings they generate a small synthetic set (`tests/conftest.py`). That data only checks that the code behaves. Nothing in the Results section comes from it.

`.github/workflows/tests.yml` runs the same command on push and pull request.

## Results

Everything below is from the real MovieLens 100K file (100,000 ratings, 943 users, 1,682 films, September 1997 to April 1998), produced by the four `tune` and `evaluate` commands above. The full tables for k = 5, 10 and 20, the tuning trials and the charts are in `results/`.

### Per-user temporal split

79,619 train ratings, 20,381 test ratings. 907 of 943 users have at least one relevant test item and are scored. 88 test ratings are on films that are not in train.

| model | precision@10 | recall@10 | NDCG@10 (95% CI) |
|---|---|---|---|
| popularity | 0.078 | 0.071 | 0.098 (0.089 to 0.109) |
| item kNN | 0.129 | 0.147 | 0.174 (0.160 to 0.187) |
| implicit ALS | 0.128 | 0.150 | 0.171 (0.159 to 0.183) |

![Per-user split metrics](results/metrics_per-user.png)

Both personalised models are well above the popularity baseline, and their intervals do not overlap with it. Item kNN and ALS are too close to separate: the intervals overlap almost completely, and no paired test has been run.

Tuned settings: popularity `min_rating=4`; item kNN `k=200, shrink=0, min_rating=4`; ALS `factors=32, reg=10, alpha=1, min_rating=4`.

### Global temporal split

79,999 train ratings, 20,001 test ratings. Of the 301 users who rate anything after the cutoff, 192 have no ratings before it. They account for 17,048 of the test ratings and cannot be scored by any of these models. 95 users are left.

| model | precision@10 | recall@10 | NDCG@10 (95% CI) |
|---|---|---|---|
| popularity | 0.127 | 0.108 | 0.160 (0.109 to 0.212) |
| item kNN | 0.103 | 0.066 | 0.119 (0.081 to 0.164) |
| implicit ALS | 0.142 | 0.122 | 0.194 (0.143 to 0.249) |

![Global split metrics](results/metrics_global.png)

With 95 users the intervals are wide and all three overlap, so this table does not rank the models. The stricter split throws away 85% of the test ratings, because most MovieLens 100K users rate all their films in one sitting and are either entirely before or entirely after the cutoff.

Tuned settings: popularity `min_rating=4`; item kNN `k=20, shrink=10, min_rating=4`; ALS `factors=16, reg=10, alpha=1, min_rating=4`.

### Other observations from these runs

- Counting only ratings of 4 or 5 as interactions won on validation for every model on both splits.
- ALS is sensitive to its settings. Across the 54 grid points, validation NDCG@10 ranged from 0.075 to 0.159 on the per-user split. Item kNN ranged from 0.142 to 0.171 over 24 points.
- On the per-user split, fitting on the full training set took 0.04 s for item kNN and 0.81 s for ALS (32 factors, 15 iterations) on a laptop CPU. The grid searches took between 54 and 68 s (per-user) and between 43 and 47 s (global) over three runs. The grid search time is printed by `mlrec tune` and is not stored in `results/`. The metrics do not vary: repeated runs of all four commands gave identical tables.

## Not run yet

- The GitHub Actions workflow. It is written but has never run, because nothing has been pushed. It needs a GitHub repository.
- Other Python versions. `pyproject.toml` allows 3.11 and later. Only 3.13.9 was used.
- Larger MovieLens datasets (1M, 20M). The download script and the dense matrices are specific to 100K. 1M needs a second loader for its file format. 20M needs sparse matrices, which this code does not have.
- A paired significance test between item kNN and ALS, and repeated ALS runs with different seeds. All ALS numbers above come from seed 0.

## Limitations

- In the per-user split, a user's training ratings can be newer than another user's test ratings, so the models see co-rating patterns "from the future". The global split avoids this and leaves 95 users.
- MovieLens 100K timestamps are coarse for this purpose. 498 of 943 users gave all their ratings within one hour, and for 470 users the per-user cut falls between ratings with the same timestamp. For those users the order is decided by item id, so "most recent 20%" is partly arbitrary.
- Several tuned values sit on the edge of their grid: `alpha=1` for ALS on both splits, `k=200` and `shrink=0` for item kNN on the per-user split, and `k=20` and `factors=16` on the global split. A wider grid might do better.
- The models are tuned on NDCG@10 only, on one validation split.
- Offline metrics count a recommendation as wrong when the user never rated the film, even if they would have liked it. The absolute numbers say little about how the lists would do with real users. They are for comparing models under the same protocol.
- Users and items with no training data are dropped, so the cold-start problem is measured (192 users in the global split) but not addressed.
- Everything is dense NumPy. That is fine for 943 x 1,682 and would not scale to millions of users.

## Next steps

- Paired bootstrap on per-user NDCG differences to settle item kNN against ALS.
- Wider grids for `k` and `alpha`, and several ALS seeds.
- A rolling global split (several cutoffs) to get more than 95 test users under the strict protocol.
- A fallback to popularity for users with no history, so cold-start users are scored too.
- Sparse matrices and a MovieLens 1M loader.

## References

- F. M. Harper and J. A. Konstan. The MovieLens Datasets: History and Context. ACM TiiS 5(4), 2015.
- Y. Hu, Y. Koren and C. Volinsky. Collaborative Filtering for Implicit Feedback Datasets. ICDM 2008.

## License

MIT for the code, see `LICENSE`. The MovieLens data has its own terms from GroupLens.
