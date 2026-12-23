"""Expose test plugins through the same entry-point discovery as installed plugins."""

from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from reme.core.entry_point import PLUGIN_ENTRY_POINT_GROUP, find_entry_points


@pytest.fixture
def review_plugin(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent / "fixtures"))

    def find(group, name):
        if (group, name) == (PLUGIN_ENTRY_POINT_GROUP, "test-review"):
            return [EntryPoint(name=name, value="review_plugin", group=group)]
        return find_entry_points(group, name)

    monkeypatch.setattr("reme.plugin.manager.find_entry_points", find)
