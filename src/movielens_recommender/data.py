"""Download and load MovieLens 100K."""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ML100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
# Published by GroupLens next to the archive (ml-100k.zip.md5).
ML100K_MD5 = "0e33842e24a9c977be4e0107933c0723"
DEFAULT_DATA_DIR = Path("data/raw")

_MEMBERS = {"ml-100k/u.data": "u.data", "ml-100k/u.item": "u.item"}


def download_ml100k(
    dest_dir: Path = DEFAULT_DATA_DIR,
    url: str = ML100K_URL,
    expected_md5: str | None = ML100K_MD5,
) -> Path:
    """Fetch the archive, verify its checksum and extract u.data and u.item; skip if both exist."""
    dest_dir = Path(dest_dir)
    targets = {member: dest_dir / name for member, name in _MEMBERS.items()}
    if all(path.exists() for path in targets.values()):
        return targets["ml-100k/u.data"]

    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()

    if expected_md5 is not None:
        actual = hashlib.md5(payload).hexdigest()
        if actual != expected_md5:
            raise ValueError(f"checksum mismatch for {url}: expected {expected_md5}, got {actual}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    # Members are written to fixed paths, so names inside the archive cannot escape dest_dir.
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for member, path in targets.items():
            path.write_bytes(archive.read(member))
    return targets["ml-100k/u.data"]


def load_ratings(path: Path) -> pd.DataFrame:
    """Read u.data (tab separated: user id, item id, rating, unix timestamp)."""
    ratings = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
        dtype={"user_id": "int64", "item_id": "int64", "rating": "int64", "timestamp": "int64"},
    )
    if ratings.duplicated(["user_id", "item_id"]).any():
        raise ValueError(f"{path} contains more than one rating for a user-item pair")
    return ratings


def load_titles(path: Path) -> dict[int, str]:
    """Read u.item (pipe separated, Latin-1) and return item id -> title."""
    items = pd.read_csv(
        path, sep="|", header=None, usecols=[0, 1], names=["item_id", "title"], encoding="latin-1"
    )
    return dict(zip(items["item_id"], items["title"]))
