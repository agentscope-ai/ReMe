"""Exercise native macOS replacement ACLs against isolated Notebook transactions."""

# pylint: disable=protected-access

from contextlib import contextmanager
from datetime import datetime, timezone
import os
import subprocess
import sys
from unittest.mock import patch

import pytest

from reme.schema import Idea, Todo
from reme.steps.proactive.tools._notebook_store import NotebookStore

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="requires native macOS filesystem ACLs")


@contextmanager
def request(workspace, *, write=False):
    """Use fresh storage state and the same process lease as public Notebook calls."""
    store = NotebookStore(workspace, "project")
    with store.lease(write=write):
        yield store


@contextmanager
def deny(path, permission):
    """Only the isolated test target receives a native deny ACL."""
    import pwd

    username = pwd.getpwuid(os.getuid()).pw_name
    subprocess.run(
        ["/bin/chmod", "+a", f"user:{username} deny {permission}", str(path)],
        check=True,
        capture_output=True,
        timeout=10,
    )
    try:
        yield
    finally:
        subprocess.run(["/bin/chmod", "-N", str(path)], check=True, capture_output=True, timeout=10)


@pytest.mark.parametrize("model", [Todo, Idea])
@pytest.mark.parametrize("denied_target", ["source", "archive", "directory"])
@pytest.mark.parametrize("recovering", [False, True])
def test_replacement_acl_preserves_sources_and_recoverability(tmp_path, model, denied_target, recovering):
    """Replacement denials precede every publication, including recovery retries."""
    workspace = tmp_path.resolve()
    kind = "todos" if model is Todo else "ideas"
    item = model(id="keep", project="a", text="Keep this record")
    closed = item.model_copy(
        update={"closed_at": datetime.now(timezone.utc), **({"status": "closed"} if model is Todo else {})},
    )
    with request(workspace, write=True) as store:
        store.put(kind, item)
    with request(workspace, write=True) as store:
        store.put(kind, model(id="other", project="b", text="Independent"))
    root = workspace / "project"
    if recovering:
        with patch.object(NotebookStore, "_publish", side_effect=OSError("interrupted before publication")):
            with pytest.raises(OSError, match="interrupted before publication"):
                with request(workspace, write=True) as store:
                    store.put(kind, closed, item)
        assert (root / ".pending.json").exists()
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    directory = root / "a"
    target = (
        directory
        if denied_target == "directory"
        else directory / f"{kind}{'_archive.jsonl' if denied_target == 'archive' else '.json'}"
    )
    with deny(target, "delete_child" if denied_target == "directory" else "delete"):
        with target.open("rb+") if target.is_file() else os.scandir(target):
            pass
        with pytest.raises(PermissionError, match="no permission to replace"):
            with request(workspace, write=not recovering) as store:
                if recovering:
                    pytest.fail("recovery published targets despite the replacement denial")
                store.put(kind, closed, item)
        assert all(path.read_bytes() == content for path, content in before.items())
        assert (root / ".pending.json").exists() == recovering
        if not recovering:
            assert not list(root.glob(".notebook-*.tmp"))
            with request(workspace) as store:
                assert store.get(kind, item.id) == item
                assert [entry.id for entry in store.records(kind, project="b")] == ["other"]
    if not recovering:
        with request(workspace, write=True) as store:
            store.put(kind, closed, item)
    with request(workspace) as store:
        assert store.get(kind, item.id) == closed
    assert not (root / ".pending.json").exists()
