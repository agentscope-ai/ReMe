"""Discover a fixture with the same entry point and manifest as installed plugins."""

from importlib.metadata import EntryPoint
from pathlib import Path
from types import SimpleNamespace

import pytest

from reme.app.plugin import manager


@pytest.fixture
def review_plugin(monkeypatch):
    root = Path(__file__).parent / "fixtures"
    monkeypatch.syspath_prepend(str(root))
    entry = EntryPoint(name="test-review", value="review_plugin", group="reme.plugins")
    entry = entry._for(SimpleNamespace(name="review-plugin", version="1", requires=[], locate_file=root.joinpath))
    original = manager.discover

    def discover(group):
        entries = original(group)
        if group == entry.group:
            entries[entry.name] = [entry]
        return entries

    monkeypatch.setattr(manager, "discover", discover)
