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
    entry = entry._for(SimpleNamespace(version="1", locate_file=root.joinpath))
    original = manager.discover

    def discover(group):
        return {**original(group), entry.name: [entry]}

    monkeypatch.setattr(manager, "discover", discover)
