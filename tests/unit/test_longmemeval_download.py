"""Offline checks for publishing complete LongMemEval dataset downloads."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from benchmark.longmemeval import download

pytestmark = pytest.mark.external_plugin


@pytest.fixture
def target(tmp_path, monkeypatch):
    """Keep every downloaded byte inside the isolated test directory."""
    monkeypatch.setattr(download, "TARGET_DIR", str(tmp_path))
    return tmp_path / "dataset.json"


def test_completed_download_is_published_only_after_transfer(target, monkeypatch):
    """Readers cannot find the final dataset while it is still downloading."""
    payload = b'[{"question_id": "complete"}]'

    def retrieve(_url, destination, **_kwargs):
        temporary = Path(destination)
        assert temporary.parent == target.parent
        assert not target.exists()
        temporary.write_bytes(payload)
        assert not target.exists()

    monkeypatch.setattr(download.urllib.request, "urlretrieve", retrieve)

    download.download_file(target.name)

    assert target.read_bytes() == payload
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("failure", [KeyboardInterrupt, OSError])
def test_interrupted_or_failed_download_can_be_retried(target, monkeypatch, failure):
    """A partial transfer cannot make the next invocation skip the dataset."""
    attempts = []

    def retrieve(_url, destination, **_kwargs):
        attempts.append(destination)
        Path(destination).write_bytes(b"partial" if len(attempts) == 1 else b"complete")
        if len(attempts) == 1:
            raise failure("synthetic interrupted transfer")

    monkeypatch.setattr(download.urllib.request, "urlretrieve", retrieve)
    expected_error = KeyboardInterrupt if failure is KeyboardInterrupt else SystemExit
    with pytest.raises(expected_error) as caught:
        download.download_file(target.name)
    if failure is OSError:
        assert caught.value.code == 1
    assert not target.exists()
    assert not list(target.parent.iterdir())

    download.download_file(target.name)

    assert len(attempts) == 2
    assert target.read_bytes() == b"complete"
    assert list(target.parent.iterdir()) == [target]


def test_existing_dataset_is_preserved_and_not_downloaded(target, monkeypatch):
    """An existing user-owned dataset keeps the documented skip behavior."""
    target.write_bytes(b"existing dataset")
    retrieve = Mock(side_effect=AssertionError("existing dataset must be skipped"))
    monkeypatch.setattr(download.urllib.request, "urlretrieve", retrieve)

    download.download_file(target.name)

    retrieve.assert_not_called()
    assert target.read_bytes() == b"existing dataset"
    assert list(target.parent.iterdir()) == [target]


def test_failed_publication_cleans_up_the_download(target, monkeypatch):
    """A failed atomic rename does not leave a partial or a completed temporary file."""
    monkeypatch.setattr(
        download.urllib.request,
        "urlretrieve",
        lambda _url, destination, **_kwargs: Path(destination).write_bytes(b"complete"),
    )
    monkeypatch.setattr(download.os, "replace", Mock(side_effect=OSError("synthetic publication failure")))

    with pytest.raises(SystemExit, match="1"):
        download.download_file(target.name)

    assert not target.exists()
    assert not list(target.parent.iterdir())
