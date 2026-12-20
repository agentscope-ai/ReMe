import pytest
from reme_engine import RemeEngine, RemeEngineError, RemeJsonlWatcher


def test_resolve_limits():
    engine, ops = RemeEngine.resolve_limits({"input_chunk_bytes": 5}, {"max_record_bytes": 12})
    assert engine["input_chunk_bytes"] == 5
    assert ops["max_record_bytes"] == 12
    with RemeEngine(engine) as native:
        native.validate("head", {}, ops)
    _, capped = RemeEngine.resolve_limits({}, {"max_state_bytes": 1 << 28})
    assert capped["max_state_bytes"] == engine["max_state_bytes"]
    for override in ({"max_sort_bytes": 0}, {"unknown": 1}):
        with pytest.raises(RemeEngineError):
            RemeEngine.resolve_limits({}, override)


def test_restore_files(tmp_path):
    watcher = RemeJsonlWatcher(tmp_path)
    assert str(watcher.root) == str(tmp_path.resolve())
    watcher.restore_files(b"{}")
