import pandas as pd
import pytest

from movielens_recommender.split import global_temporal_split, per_user_temporal_split


def _rows(frame: pd.DataFrame) -> set[tuple[int, int]]:
    return set(zip(frame["user_id"], frame["item_id"]))


@pytest.mark.parametrize("split", [per_user_temporal_split, global_temporal_split])
def test_split_partitions_the_ratings(split, synthetic_ratings):
    train, test = split(synthetic_ratings)
    assert len(train) + len(test) == len(synthetic_ratings)
    assert _rows(train).isdisjoint(_rows(test))
    assert _rows(train) | _rows(test) == _rows(synthetic_ratings)


def test_per_user_split_holds_out_each_users_latest_ratings(synthetic_ratings):
    train, test = per_user_temporal_split(synthetic_ratings, test_fraction=0.2)
    last_train = train.groupby("user_id")["timestamp"].max()
    first_test = test.groupby("user_id")["timestamp"].min()
    assert (last_train[first_test.index] <= first_test).all()
    # 15 ratings per user in the fixture, so ceil(15 * 0.2) = 3 are held out.
    assert (test.groupby("user_id").size() == 3).all()


def test_per_user_split_keeps_one_training_rating_for_tiny_users():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 2, 2],
            "item_id": [10, 10, 11],
            "rating": [5, 4, 3],
            "timestamp": [100, 100, 200],
        }
    )
    train, test = per_user_temporal_split(ratings, test_fraction=0.9)
    assert set(train["user_id"]) == {1, 2}
    assert _rows(test) == {(2, 11)}


def test_global_split_puts_every_test_rating_after_every_train_rating(synthetic_ratings):
    train, test = global_temporal_split(synthetic_ratings, test_fraction=0.25)
    assert train["timestamp"].max() < test["timestamp"].min()
    assert len(test) / len(synthetic_ratings) == pytest.approx(0.25, abs=0.02)


@pytest.mark.parametrize("fraction", [0, 1, -0.1])
def test_invalid_fraction_is_rejected(fraction, synthetic_ratings):
    with pytest.raises(ValueError):
        per_user_temporal_split(synthetic_ratings, test_fraction=fraction)
