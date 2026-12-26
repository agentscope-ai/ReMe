"""Expose test plugins through the same entry-point discovery as installed plugins."""

from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from reme.plugin import installed


@pytest.fixture
def review_plugin(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent / "fixtures"))

    entry = EntryPoint(name="test-review", value="review_plugin", group=installed.PLUGIN_ENTRY_POINT_GROUP)
    plugin = installed.InstalledPlugin(entry.name, entry.value, "test-review", "1", entry)
    monkeypatch.setattr(installed, "installed_plugins", lambda: [plugin])
