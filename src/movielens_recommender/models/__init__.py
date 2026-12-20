"""Recommender models with a common fit(ratings) / score(users) interface."""

from movielens_recommender.models.als import ImplicitALS
from movielens_recommender.models.item_knn import ItemKNN
from movielens_recommender.models.popularity import Popularity

__all__ = ["ImplicitALS", "ItemKNN", "Popularity"]
