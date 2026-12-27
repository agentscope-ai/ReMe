"""Session ingestion backends."""

from importlib import import_module

_MODULES = {
    "BaseHarnessWatcher": "base",
    "BaseJsonlWatcher": "base_jsonl",
    "BaseSQLiteWatcher": "base_sqlite",
    "ClaudeCodeWatcher": "claude_code",
    "CodexWatcher": "codex",
    "HermesWatcher": "hermes",
    "OpenClawWatcher": "openclaw",
    "HarnessStore": "store",
}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module("." + _MODULES[name], __name__), name)
    globals()[name] = value
    return value
