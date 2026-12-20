"""Download MovieLens 100K into data/raw. Usage: python scripts/download_data.py [--dest DIR]"""

import argparse
from pathlib import Path

from movielens_recommender.data import DEFAULT_DATA_DIR, download_ml100k


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    ratings_path = download_ml100k(args.dest)
    print(f"ratings: {ratings_path}")


if __name__ == "__main__":
    main()
