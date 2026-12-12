"""Check the Auto Fin source project against its historical ReMe CLI."""

from pathlib import Path

import pytest
from reme import plugin_cli


@pytest.mark.external_plugin
def test_validate_local_auto_fin_project():
    repository = Path(__file__).resolve().parents[2]

    names = plugin_cli._validate_local(repository / "plugins" / "auto-fin")

    assert names == ["auto-fin"]
