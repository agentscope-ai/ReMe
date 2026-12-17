"""Keep built-in Watchers away from the developer's native session directories."""

import pytest


@pytest.fixture(autouse=True)
def isolated_harness_roots(monkeypatch, tmp_path_factory):
    root = tmp_path_factory.getbasetemp()
    monkeypatch.setenv("REME_CODEX_SESSIONS", str(root / "codex-sessions"))
    monkeypatch.setenv("REME_CLAUDE_PROJECTS", str(root / "claude-projects"))
