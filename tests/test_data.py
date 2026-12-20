import hashlib
import io
import zipfile

import pytest

from movielens_recommender import data


def _fake_archive() -> bytes:
    """A zip with the same member names as ml-100k.zip and two synthetic rows."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("ml-100k/u.data", "1\t10\t5\t100\n2\t11\t3\t200\n")
        archive.writestr("ml-100k/u.item", "10|First Film (1990)|x\n11|Caf\xe9 Film (1991)|y\n".encode("latin-1"))
        archive.writestr("ml-100k/README", "not extracted")
    return buffer.getvalue()


@pytest.fixture
def fake_download(monkeypatch):
    """Replace the network call with an in-memory archive."""
    payload = _fake_archive()
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(payload))
    return payload


def test_download_extracts_only_the_needed_files(tmp_path, fake_download):
    md5 = hashlib.md5(fake_download).hexdigest()
    ratings_path = data.download_ml100k(tmp_path, expected_md5=md5)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["u.data", "u.item"]

    ratings = data.load_ratings(ratings_path)
    assert ratings.to_dict("records") == [
        {"user_id": 1, "item_id": 10, "rating": 5, "timestamp": 100},
        {"user_id": 2, "item_id": 11, "rating": 3, "timestamp": 200},
    ]
    assert data.load_titles(tmp_path / "u.item") == {10: "First Film (1990)", 11: "Café Film (1991)"}


def test_download_rejects_a_wrong_checksum(tmp_path, fake_download):
    with pytest.raises(ValueError, match="checksum mismatch"):
        data.download_ml100k(tmp_path, expected_md5="0" * 32)
    assert list(tmp_path.iterdir()) == []


def test_download_is_skipped_when_files_exist(tmp_path, monkeypatch):
    (tmp_path / "u.data").write_text("1\t10\t5\t100\n")
    (tmp_path / "u.item").write_text("10|First Film (1990)|x\n")

    def fail(*args, **kwargs):
        raise AssertionError("network must not be used")

    monkeypatch.setattr(data.urllib.request, "urlopen", fail)
    assert data.download_ml100k(tmp_path) == tmp_path / "u.data"


def test_duplicate_ratings_are_rejected(tmp_path):
    path = tmp_path / "u.data"
    path.write_text("1\t10\t5\t100\n1\t10\t4\t200\n")
    with pytest.raises(ValueError, match="more than one rating"):
        data.load_ratings(path)
