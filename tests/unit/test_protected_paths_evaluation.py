"""The offline workflow gate exercises real file-system Jobs."""

from benchmark.protected_paths.__main__ import evaluate


async def test_protected_paths_gate(tmp_path):
    report = await evaluate(tmp_path)
    assert report == {
        "version": 1,
        "passed": True,
        "checks": {
            "authorized_write": True,
            "authorized_read": True,
            "sibling_read_denied": True,
            "sibling_write_denied": True,
            "protected_source_unchanged": True,
        },
    }
