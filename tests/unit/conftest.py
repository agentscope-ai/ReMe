"""Keep shipped presets offline and isolated from local sessions."""

import pytest

from reme import Application
from reme.config import resolve_app_config


@pytest.fixture
def make_app(tmp_path, monkeypatch):
    monkeypatch.setenv("REME_CODEX_SESSIONS", str(tmp_path / "codex"))
    monkeypatch.setenv("REME_CLAUDE_PROJECTS", str(tmp_path / "claude"))
    monkeypatch.setenv("REME_OPENCLAW_AGENTS", str(tmp_path / "openclaw"))
    monkeypatch.setenv("REME_HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("REME_SERVICE_INFO", "")

    def start(preset="file_system", **options):
        config = resolve_app_config(
            config=preset, workspace_dir=str(tmp_path / "workspace"), log_config=False, log_to_file=False, **options
        )
        app = Application(**config)
        app.context.schedule_cron = False
        return app

    return start
