"""The offline workflow gate exercises real file-system Jobs."""

from types import SimpleNamespace

from pathlib import Path

import pytest

from benchmark.protected_paths.__main__ import denied_by_scope, evaluate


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
            "request_scope_denied": True,
            "request_cannot_expand_grant": True,
            "request_scope_reset": True,
            "protected_source_unchanged": True,
        },
    }


@pytest.mark.parametrize("shell", [False, True])
def test_gate_distinguishes_permission_denial_from_other_failures(shell):
    def result(success, code):
        error = {"code": code}
        metadata = {"reme_shell": {"error": error}} if shell else {"error": error}
        return SimpleNamespace(success=success, metadata=metadata)

    assert denied_by_scope(result(False, "permission_denied"), shell=shell)
    assert not denied_by_scope(result(False, "io_error"), shell=shell)
    assert not denied_by_scope(result(True, "permission_denied"), shell=shell)


async def test_unreadable_protected_evidence_fails_closed(tmp_path, monkeypatch):
    original = Path.read_bytes

    def unreadable(path, *args, **kwargs):
        if path.name == "private.md":
            raise PermissionError("unreadable evidence")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    report = await evaluate(tmp_path)
    assert not report["passed"]
    assert not report["checks"]["protected_source_unchanged"]


def test_protected_evidence_checks_exact_bytes(tmp_path):
    from benchmark.protected_paths.__main__ import matches_text

    path = tmp_path / "private.md"
    path.write_bytes(b"private sentinel\r\n")
    assert not matches_text(path, "private sentinel\n")
    path.write_bytes(b"private sentinel\n")
    assert matches_text(path, "private sentinel\n")
