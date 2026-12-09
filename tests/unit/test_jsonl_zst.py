"""Failure and retry behavior for compressed index snapshots."""

from unittest.mock import patch

import pytest

from reme.utils.files.jsonl_zst import read_jsonl_zst, write_jsonl_zst


@pytest.mark.parametrize("failure", ["encode", "replace"])
def test_failed_snapshot_removes_only_its_temporary_file(tmp_path, failure):
    """A failed save keeps the last complete revision and does not strand a new snapshot."""
    target = tmp_path / "chunks.jsonl.zst"
    write_jsonl_zst(target, ['"original"'])
    original = target.read_bytes()
    other_writer = tmp_path / ".chunks.jsonl.zst.other.tmp"
    other_writer.write_bytes(b"in progress")

    if failure == "encode":
        with pytest.raises(UnicodeEncodeError):
            write_jsonl_zst(target, ['"first"', '"雪"'], encoding="ascii")
    else:
        with patch("os.replace", side_effect=PermissionError("destination busy")):
            with pytest.raises(PermissionError, match="destination busy"):
                write_jsonl_zst(target, ['"first"'])

    assert target.read_bytes() == original
    assert set(tmp_path.iterdir()) == {target, other_writer}
    assert other_writer.read_bytes() == b"in progress"

    write_jsonl_zst(target, ['"retry"'])
    assert list(read_jsonl_zst(target)) == ['"retry"\n']
