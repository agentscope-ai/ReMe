"""Notebook project files, public operations and recoverable cross-file moves."""

# pylint: disable=protected-access,redefined-outer-name

import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from stat import S_IMODE
from types import SimpleNamespace

from fastmcp import Client
import httpx
from pydantic import ValidationError
import pytest
import pytest_asyncio

from reme.core.context import ApplicationContext
from reme.components.client.http_client import HttpClient
from reme.components.client.mcp_client import MCPClient
from reme.components.job import BaseJob
from reme.components.service import HttpService
from reme.config import resolve_app_config
from reme.schema import Idea, IdeaRequest, Todo, TodoRequest
from reme.schema.notebook import normalize_project
from reme.steps.proactive.tools import ManageNotebookStep
from reme.steps.proactive.tools import _notebook_store as _store

_PROJECT_NAMES = json.loads(
    (Path(__file__).parents[1] / "fixtures/notebook_project_names.json").read_text(encoding="utf-8"),
)


@pytest_asyncio.fixture
async def jobs(tmp_path, request):
    """Run registered Steps against isolated files without models or a real service."""
    config = resolve_app_config(config="proactive", log_config=False)
    context = ApplicationContext(workspace_dir=str(tmp_path), **getattr(request, "param", {}))
    job = BaseJob(name="manage_notebook", app_context=context, **config["jobs"]["manage_notebook"])
    context.jobs = {"manage_notebook": job}
    await job.start()
    yield context.jobs
    await job.close()


async def call(jobs, name, **kwargs):
    """Return successful API payloads, retaining actual transport validation."""
    response = await jobs["manage_notebook"](
        **({"kind": name} if kwargs.get("action") != "list_projects" else {}),
        **kwargs,
    )
    assert response.success, response.answer
    return response.answer


def read(path):
    """Read the source format independently of the store."""
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()] if path.suffix == ".jsonl" else json.loads(text)


@pytest.mark.parametrize("case", _PROJECT_NAMES["normalized"])
def test_project_normalization_matches_shared_client_examples(case):
    """Both languages consume the same expected lowercase and Unicode identities."""
    assert normalize_project(case["input"]) == case["output"]


@pytest.mark.parametrize("case", _PROJECT_NAMES["normalized"])
@pytest.mark.parametrize("kind", ["todo", "idea"])
@pytest.mark.asyncio
async def test_normalized_projects_round_trip_through_requests(jobs, tmp_path, case, kind):
    """Request validation and directory lookup use the same identity as Studio."""
    item = await call(jobs, kind, action="create", project=case["input"], text="Entry")
    assert item["project"] == case["output"]
    assert (tmp_path / "project" / case["output"]).is_dir()
    for project in (case["input"], case["output"]):
        assert (await call(jobs, kind, action="list", project=project))["items"][0]["id"] == item["id"]


@pytest.mark.parametrize("kind", ["todo", "idea"])
@pytest.mark.asyncio
async def test_project_files_archive_move_and_restore(jobs, tmp_path, kind):
    """Every project has four files; moves and restoration retain identity and data."""
    extra = {"progress_text": "Tests passed", "due_date": "2026-12-08"} if kind == "todo" else {}
    item = await call(jobs, kind, action="create", project=" ReMe ", text="Ship", **extra)
    project = tmp_path / "project/reme"
    assert item["project"] == "reme"
    assert {path.name for path in project.iterdir()} == set(_store.PROJECT_FILES)
    assert read(project / f"{kind}s.json") == [{key: value for key, value in item.items() if key != "project"}]
    assert all(path.read_bytes() == b"" for path in project.glob("*.jsonl"))
    if kind == "todo":
        closed = await call(jobs, kind, action="update", id=item["id"], status="closed", close_note="Released")
    else:
        closed = await call(jobs, kind, action="archive", id=item["id"])
    assert read(project / f"{kind}s.json") == []
    assert read(project / f"{kind}s_archive.jsonl")[0]["id"] == item["id"]
    edited = await call(jobs, kind, action="update", id=item["id"], text="Ship, verified", project="Release")
    assert edited["closed_at"] == closed["closed_at"] and edited["project"] == "release"
    assert read(project / f"{kind}s_archive.jsonl") == []
    target = tmp_path / "project/release"
    assert read(target / f"{kind}s_archive.jsonl")[0]["text"] == "Ship, verified"
    restored = await call(
        jobs,
        kind,
        action="update" if kind == "todo" else "restore",
        id=item["id"],
        **({"status": "pending"} if kind == "todo" else {}),
    )
    assert restored["id"] == item["id"] and restored["created_at"] == item["created_at"]
    assert "closed_at" not in restored and "close_note" not in restored
    if kind == "todo":
        assert restored["progress"] == item["progress"] and restored["due_date"] == item["due_date"]
    assert read(target / f"{kind}s_archive.jsonl") == []
    assert read(target / f"{kind}s.json")[0]["id"] == item["id"]
    assert not list((tmp_path / "project").glob(".notebook-*.tmp"))
    assert not (tmp_path / "project/.pending.json").exists()


@pytest.mark.parametrize("kind", ["todo", "idea"])
@pytest.mark.parametrize("zero_entry_identity", [False, True])
@pytest.mark.asyncio
async def test_existing_project_supports_repeated_writes(jobs, tmp_path, monkeypatch, kind, zero_entry_identity):
    """Cached Windows DirEntry identities must not reject ordinary existing projects."""
    first = await call(jobs, kind, action="create", project="a", text="First")
    if zero_entry_identity:
        scandir = _store.os.scandir

        class WindowsEntry:
            """Windows directory enumeration does not provide inode or device IDs."""

            def __init__(self, entry):
                self.entry = entry

            def __getattr__(self, name):
                return getattr(self.entry, name)

            def stat(self, *, follow_symlinks=True):
                """Match the zero IDs returned by Windows directory enumeration."""
                info = self.entry.stat(follow_symlinks=follow_symlinks)
                return SimpleNamespace(st_mode=info.st_mode, st_dev=0, st_ino=0)

        @contextmanager
        def scan(path):
            with scandir(path) as entries:
                yield (WindowsEntry(entry) for entry in entries) if Path(path) == tmp_path / "project" else entries

        monkeypatch.setattr(_store.os, "scandir", scan)
    second = await call(jobs, kind, action="create", project="a", text="Second")
    edited = await call(jobs, kind, action="update", id=first["id"], text="Updated")
    assert edited["text"] == "Updated"
    items = (await call(jobs, kind, action="list", project="a"))["items"]
    assert {item["id"] for item in items} == {first["id"], second["id"]}
    assert not (tmp_path / "project/.pending.json").exists()


@pytest.mark.parametrize("kind", ["todo", "idea"])
@pytest.mark.parametrize("denied_file", ["source", "archive"])
@pytest.mark.asyncio
async def test_delete_denial_fails_before_committing_a_transaction(jobs, tmp_path, monkeypatch, kind, denied_file):
    """Opening a target for writing cannot substitute for permission to replace it."""
    item = await call(jobs, kind, action="create", project="a", text="Keep active")
    await call(jobs, kind, action="create", project="b", text="Independent")
    root = tmp_path / "project"
    denied = root / "a" / f"{kind}s{'_archive.jsonl' if denied_file == 'archive' else '.json'}"
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    original_access = _store.os.access

    def access(path, mode):
        if mode == 1 << 12:
            return Path(path) != denied
        if mode == (1 << 10) | (1 << 11):
            return original_access(path, _store.os.W_OK | _store.os.X_OK)
        return original_access(path, mode)

    monkeypatch.setattr(_store, "sys", SimpleNamespace(platform="darwin"), raising=False)
    monkeypatch.setattr(_store.os, "access", access)
    response = await jobs["manage_notebook"](
        kind=kind,
        action="update" if kind == "todo" else "archive",
        id=item["id"],
        **({"status": "closed"} if kind == "todo" else {}),
    )
    assert not response.success and "PermissionError" in response.answer
    assert str(denied) in response.answer
    assert all(path.read_bytes() == content for path, content in before.items())
    assert not (root / ".pending.json").exists()
    assert not list(root.glob(".notebook-*.tmp"))
    assert await call(jobs, kind, action="get", id=item["id"]) == item
    assert (await call(jobs, kind, action="list", project="b"))["total"] == 1


@pytest.mark.parametrize("kind", ["todo", "idea"])
@pytest.mark.parametrize("archived", [False, True])
@pytest.mark.asyncio
async def test_filesystem_project_aliases_cannot_change_records(jobs, tmp_path, kind, archived):
    """Case-insensitive directory aliases cannot become separate move destinations."""
    item = await call(jobs, kind, action="create", project="σ", text="Keep this record")
    source, alias = tmp_path / "project/σ", tmp_path / "project/ς"
    if not alias.exists() or not source.samefile(alias):
        pytest.skip("filesystem distinguishes the two project names")
    if archived:
        item = await call(
            jobs,
            kind,
            action="update" if kind == "todo" else "archive",
            id=item["id"],
            **({"status": "closed"} if kind == "todo" else {}),
        )
    before = {path: path.read_bytes() for path in (tmp_path / "project").rglob("*") if path.is_file()}
    requests = [
        {"action": "update", "id": item["id"], "project": "ς"},
        {"action": "create", "project": "ς", "text": "Alias creation"},
    ]
    if kind == "todo" and not archived:
        requests.append({"action": "update", "id": item["id"], "project": "ς", "status": "closed"})
    for request in requests:
        response = await jobs["manage_notebook"](kind=kind, **request)
        assert not response.success
        assert all(path.read_bytes() == content for path, content in before.items())
        assert not (tmp_path / "project/.pending.json").exists()
        assert not list((tmp_path / "project").glob(".notebook-*.tmp"))
        assert await call(jobs, kind, action="get", id=item["id"]) == item


@pytest.mark.asyncio
async def test_distinct_directories_with_equal_casefold_names_can_move_records(jobs, tmp_path):
    """Filesystem identity, rather than Unicode casefold alone, determines aliases."""
    item = await call(jobs, "todo", action="create", project="σ", text="Move normally")
    if (tmp_path / "project/ς").exists():
        pytest.skip("filesystem aliases the two project names")
    await call(jobs, "todo", action="create", project="ς", text="Independent record")
    moved = await call(jobs, "todo", action="update", id=item["id"], project="ς")
    assert moved["project"] == "ς"
    assert (await call(jobs, "todo", action="list", project="σ"))["total"] == 0
    assert (await call(jobs, "todo", action="list", project="ς"))["total"] == 2


def test_aliased_file_targets_are_rejected_before_staging(tmp_path, monkeypatch):
    """Distinct directory entries sharing one source inode cannot enter a transaction."""
    item = Todo(id="stable", project="a", text="Preserve both links")
    source, target = tmp_path / "project/a/todos.json", tmp_path / "project/b/todos.json"
    source.parent.mkdir(parents=True)
    target.parent.mkdir()
    source.write_text(_store.encode([_store.stored_record(item)]), encoding="utf-8")
    target.hardlink_to(source)
    store = _store.NotebookStore(tmp_path, "project")

    def unexpected_stage(*_args, **_kwargs):
        pytest.fail("aliased targets reached staging")

    monkeypatch.setattr(store, "_stage", unexpected_stage)
    with store.lease(write=True):
        with pytest.raises(ValueError, match="alias"):
            store.put("todos", item.model_copy(update={"project": "b"}), item)
    assert source.samefile(target)
    assert read(source)[0]["id"] == item.id
    assert not store.journal.exists()


@pytest.mark.parametrize("kind", ["todo", "idea"])
@pytest.mark.parametrize("readonly_archive", [False, True])
@pytest.mark.asyncio
async def test_readonly_files_fail_before_committing_a_transaction(jobs, tmp_path, kind, readonly_archive):
    """A predictable write denial leaves sources intact and unrelated queries usable."""
    item = await call(jobs, kind, action="create", project="a", text="Keep active")
    await call(jobs, kind, action="create", project="b", text="Unrelated")
    root = tmp_path / "project"
    path = root / "a" / f"{kind}s{'_archive.jsonl' if readonly_archive else '.json'}"
    mode = S_IMODE(path.stat().st_mode)
    path.chmod(0o444)
    try:
        try:
            with path.open("rb+"):
                pass
        except PermissionError:
            pass
        else:
            pytest.skip("filesystem or privileges do not enforce read-only files")
        before = {entry: entry.read_bytes() for entry in root.rglob("*") if entry.is_file()}
        response = await jobs["manage_notebook"](
            kind=kind,
            action="update" if kind == "todo" else "archive",
            id=item["id"],
            **({"status": "closed", "progress_text": "Close once"} if kind == "todo" else {}),
        )
        assert not response.success and "PermissionError" in response.answer
        assert all(entry.read_bytes() == content for entry, content in before.items())
        assert not (root / ".pending.json").exists()
        assert not list(root.glob(".notebook-*.tmp"))
        assert await call(jobs, kind, action="get", id=item["id"]) == item
        assert (await call(jobs, kind, action="list", project="b"))["total"] == 1
    finally:
        path.chmod(mode)
    closed = await call(
        jobs,
        kind,
        action="update" if kind == "todo" else "archive",
        id=item["id"],
        **({"status": "closed", "progress_text": "Close once"} if kind == "todo" else {}),
    )
    if kind == "todo":
        assert [note["text"] for note in closed["progress"]] == ["Close once"]
    assert (await call(jobs, kind, action="list", scope="archive"))["total"] == 1


@pytest.mark.asyncio
async def test_readonly_project_directory_cannot_commit_a_transaction(jobs, tmp_path):
    """Writable files inside a read-only directory still cannot be replaced."""
    item = await call(jobs, "todo", action="create", project="a", text="Keep active")
    await call(jobs, "todo", action="create", project="b", text="Independent")
    directory = tmp_path / "project/a"
    mode = S_IMODE(directory.stat().st_mode)
    directory.chmod(0o555)
    try:
        probe = directory / ".permission-probe"
        try:
            probe.touch()
        except PermissionError:
            pass
        else:
            probe.unlink()
            pytest.skip("filesystem or privileges do not enforce read-only directories")
        response = await jobs["manage_notebook"](kind="todo", action="update", id=item["id"], status="closed")
        assert not response.success
        assert not (tmp_path / "project/.pending.json").exists()
        assert await call(jobs, "todo", action="get", id=item["id"]) == item
        assert (await call(jobs, "todo", action="list", project="b"))["total"] == 1
    finally:
        directory.chmod(mode)


@pytest.mark.asyncio
async def test_recovery_checks_all_write_permissions_before_publishing(jobs, tmp_path, monkeypatch):
    """Recovery cannot partially publish when a remaining destination became read-only."""
    item = await call(jobs, "todo", action="create", text="Recover without removing the source early")

    def interrupt(*_args):
        raise OSError("interrupted before publication")

    with monkeypatch.context() as patch:
        patch.setattr(_store.NotebookStore, "_publish", interrupt)
        assert not (await jobs["manage_notebook"](kind="todo", action="update", id=item["id"], status="closed")).success
    root = tmp_path / "project"
    archive = root / "default/todos_archive.jsonl"
    mode = S_IMODE(archive.stat().st_mode)
    archive.chmod(0o444)
    try:
        try:
            with archive.open("rb+"):
                pass
        except PermissionError:
            pass
        else:
            pytest.skip("filesystem or privileges do not enforce read-only files")
        before = {entry: entry.read_bytes() for entry in root.rglob("*") if entry.is_file()}
        response = await jobs["manage_notebook"](kind="todo", action="get", id=item["id"])
        assert not response.success
        assert all(entry.read_bytes() == content for entry, content in before.items())
        assert read(root / "default/todos.json")[0]["id"] == item["id"]
        assert (root / ".pending.json").exists()
    finally:
        archive.chmod(mode)
    assert (await call(jobs, "todo", action="get", id=item["id"]))["status"] == "closed"
    assert not (root / ".pending.json").exists()


@pytest.mark.asyncio
async def test_project_discovery_and_scoped_queries(jobs, tmp_path):
    """Empty reads create nothing; directories remain discoverable when emptied."""
    assert await call(jobs, "todo", action="list_projects") == {"items": [], "total": 0}
    assert not (tmp_path / "project").exists()
    active = await call(jobs, "todo", action="create", project="A", text="First")
    idea = await call(jobs, "idea", action="create", project="B", text="Second")
    await call(jobs, "idea", action="archive", id=idea["id"])
    projects = await call(jobs, "todo", action="list_projects")
    assert projects == {
        "items": [
            {"project": "a", "todo_count": 1, "idea_count": 0},
            {"project": "b", "todo_count": 0, "idea_count": 1},
        ],
        "total": 2,
    }
    assert (await call(jobs, "todo", action="list", project=" A "))["items"][0]["id"] == active["id"]
    assert (await call(jobs, "idea", action="list", project="b", scope="archive"))["total"] == 1
    await call(jobs, "todo", action="update", id=active["id"], project="b")
    assert (await call(jobs, "todo", action="list_projects", scope="active"))["items"] == [
        {"project": "a", "todo_count": 0, "idea_count": 0},
        {"project": "b", "todo_count": 1, "idea_count": 0},
    ]


@pytest.mark.parametrize("kind", ["todo", "idea"])
@pytest.mark.parametrize("project", _PROJECT_NAMES["valid"] + ["", " ReMe ", "CAFE\u0301", "随笔"])
@pytest.mark.asyncio
async def test_canonical_project_names(jobs, tmp_path, kind, project):
    """Creation, filtering and both record models share one normalized name."""
    item = await call(jobs, kind, action="create", project=project, text="Entry")
    expected = normalize_project(project)
    assert item["project"] == expected
    assert (tmp_path / "project" / expected).is_dir()
    assert (await call(jobs, kind, action="list", project=project))["total"] == 1
    assert (await call(jobs, kind, action="get", id=item["id"]))["project"] == expected


@pytest.mark.parametrize("project", _PROJECT_NAMES["invalid"] + ["a" * 256, "中" * 86, "📚" * 64, "bad\ud800"])
@pytest.mark.parametrize("kind", ["todo", "idea"])
@pytest.mark.asyncio
async def test_invalid_projects_fail_for_reads_and_writes(jobs, tmp_path, project, kind):
    """Unsafe names cannot reach filesystem operations through any project field."""
    for action, values in (("create", {"text": "Invalid"}), ("list", {}), ("update", {"id": "missing"})):
        response = await jobs["manage_notebook"](kind=kind, action=action, project=project, **values)
        assert not response.success
    assert not (tmp_path / "project").exists()


@pytest.mark.parametrize("kind,model", [("todo", Todo), ("idea", Idea)])
@pytest.mark.asyncio
async def test_one_streamed_archive_exceeds_old_shard_and_file_limits(jobs, tmp_path, monkeypatch, kind, model):
    """A long archive is streamed; only each individual record has a size limit."""
    item = await call(jobs, kind, action="create", text="New")
    directory = tmp_path / "project/default"
    archive = directory / f"{kind}s_archive.jsonl"
    data = {"closed_at": datetime.now(timezone.utc)}
    if kind == "todo":
        data["status"] = "closed"
    archive.write_text(
        "".join(
            json.dumps(_store.stored_record(model(id=f"old-{i}", text="Archived", **data))) + "\n" for i in range(1001)
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(_store, "MAX_FILE_READ_BYTES", 512)
    await call(
        jobs,
        kind,
        action="update" if kind == "todo" else "archive",
        id=item["id"],
        **({"status": "closed"} if kind == "todo" else {}),
    )
    assert (await call(jobs, kind, action="list", scope="archive", limit=1))["total"] == 1002
    assert (await call(jobs, kind, action="get", id="old-0"))["text"] == "Archived"
    assert len(read(archive)) == 1002
    assert {path.name for path in directory.iterdir()} == set(_store.PROJECT_FILES)


@pytest.mark.parametrize("failed_file", ["default/todos.json", "default/todos_archive.jsonl"])
@pytest.mark.asyncio
async def test_interrupted_archive_recovers_once(jobs, tmp_path, monkeypatch, failed_file):
    """Fresh requests finish partially published moves without duplicate progress."""
    item = await call(jobs, "todo", action="create", text="Recover")
    original = _store.NotebookStore._publish

    def fail(store, change):
        if change["path"] == failed_file:
            raise OSError("injected interruption")
        return original(store, change)

    with monkeypatch.context() as patch:
        patch.setattr(_store.NotebookStore, "_publish", fail)
        response = await jobs["manage_notebook"](
            kind="todo",
            action="update",
            id=item["id"],
            status="closed",
            progress_text="Deployed",
        )
        assert not response.success
    assert (tmp_path / "project/.pending.json").exists()
    response = await ManageNotebookStep(app_context=jobs["manage_notebook"].app_context)(
        kind="todo",
        action="get",
        id=item["id"],
    )
    assert response.success
    assert response.answer["status"] == "closed" and len(response.answer["progress"]) == 1
    assert (await call(jobs, "todo", action="list", scope="all"))["total"] == 1
    assert read(tmp_path / "project/default/todos.json") == []
    assert len(read(tmp_path / "project/default/todos_archive.jsonl")) == 1
    assert not (tmp_path / "project/.pending.json").exists()


@pytest.mark.asyncio
async def test_pending_recovery_preserves_external_edits(jobs, tmp_path, monkeypatch):
    """A conflict blocks all remaining publications and preserves the recovery files."""
    item = await call(jobs, "todo", action="create", text="Original")
    original = _store.NotebookStore._publish

    def fail(store, change):
        if change["path"] == "default/todos_archive.jsonl":
            raise OSError("injected interruption")
        return original(store, change)

    with monkeypatch.context() as patch:
        patch.setattr(_store.NotebookStore, "_publish", fail)
        assert not (await jobs["manage_notebook"](kind="todo", action="update", id=item["id"], status="closed")).success
    path = tmp_path / "project/default/todos.json"
    path.write_text(_store.encode([{"id": item["id"], "text": "Manual edit"}]), encoding="utf-8")
    before = {path: path.read_bytes() for path in (tmp_path / "project").rglob("*") if path.is_file()}
    response = await jobs["manage_notebook"](kind="todo", action="get", id=item["id"])
    assert not response.success and "changed outside ReMe" in response.answer
    assert all(path.read_bytes() == data for path, data in before.items())


@pytest.mark.asyncio
async def test_external_edit_after_read_blocks_write(jobs, tmp_path, monkeypatch):
    """A writer cannot overwrite an external change made after its read."""
    item = await call(jobs, "todo", action="create", text="Original")
    original = _store.NotebookStore.put
    path = tmp_path / "project/default/todos.json"

    def edit(store, *args):
        path.write_text(_store.encode([{"id": item["id"], "text": "Manual edit"}]), encoding="utf-8")
        return original(store, *args)

    monkeypatch.setattr(_store.NotebookStore, "put", edit)
    response = await jobs["manage_notebook"](kind="todo", action="update", id=item["id"], text="Agent edit")
    assert not response.success and "changed outside ReMe" in response.answer
    assert read(path)[0]["text"] == "Manual edit"
    assert not (tmp_path / "project/.pending.json").exists()


@pytest.mark.asyncio
async def test_late_external_edit_blocks_the_remaining_publication(jobs, tmp_path, monkeypatch):
    """Recheck a target even when the all-file preflight has already succeeded."""
    item = await call(jobs, "todo", action="create", text="Archive")
    archive = tmp_path / "project/default/todos_archive.jsonl"
    manual = (
        json.dumps(
            {
                "id": "manual",
                "text": "User edit",
                "status": "closed",
                "closed_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        + "\n"
    )
    original = _store.NotebookStore._publish

    def publish(store, change):
        original(store, change)
        if change["path"] == "default/todos.json":
            archive.write_text(manual, encoding="utf-8")

    monkeypatch.setattr(_store.NotebookStore, "_publish", publish)
    response = await jobs["manage_notebook"](kind="todo", action="update", id=item["id"], status="closed")
    assert not response.success and "changed outside ReMe" in response.answer
    assert archive.read_text(encoding="utf-8") == manual
    assert (tmp_path / "project/.pending.json").exists()


@pytest.mark.asyncio
async def test_null_journal_cannot_discard_interrupted_move(jobs, tmp_path, monkeypatch):
    """Malformed transaction contents must preserve the sole staged copy of a record."""
    item = await call(jobs, "todo", action="create", text="Keep staged data")
    original = _store.NotebookStore._publish

    def interrupt(store, change):
        if change["path"] == "default/todos_archive.jsonl":
            raise OSError("injected interruption")
        original(store, change)

    with monkeypatch.context() as patch:
        patch.setattr(_store.NotebookStore, "_publish", interrupt)
        assert not (await jobs["manage_notebook"](kind="todo", action="update", id=item["id"], status="closed")).success
    root = tmp_path / "project"
    journal = root / ".pending.json"
    journal.write_text("null\n", encoding="utf-8")
    staged = {path: path.read_bytes() for path in root.glob(".notebook-*.tmp")}
    assert staged and read(root / "default/todos.json") == []
    response = await jobs["manage_notebook"](kind="todo", action="get", id=item["id"])
    assert not response.success and "invalid Notebook transaction" in response.answer
    assert journal.read_text(encoding="utf-8") == "null\n"
    assert all(path.read_bytes() == data for path, data in staged.items())


@pytest.mark.parametrize(
    "payload",
    ["[", "{}", '[{"text":"No ID"}]', '[{"id":"x","project":"default","text":"Duplicate owner"}]'],
)
@pytest.mark.asyncio
async def test_invalid_source_is_preserved(jobs, tmp_path, payload):
    """Malformed source files are errors, never an invitation to replace user data."""
    path = tmp_path / "project/default/todos.json"
    path.parent.mkdir(parents=True)
    path.write_text(payload, encoding="utf-8")
    assert not (await jobs["manage_notebook"](kind="todo", action="create", text="New")).success
    assert path.read_text(encoding="utf-8") == payload


@pytest.mark.parametrize(
    "relative",
    [
        "project",
        "project/default",
        "project/default/todos.json",
        "project/default/todos_archive.jsonl",
        "project/.pending.json",
        "project/.lock",
    ],
)
@pytest.mark.asyncio
async def test_symlinks_cannot_alias_project_data(jobs, tmp_path, tmp_path_factory, relative):
    """Neither internal aliases nor workspace escapes may become source paths."""
    outside = tmp_path_factory.mktemp("notebook-outside")
    external = outside / "source.json"
    external.write_text("[]", encoding="utf-8")
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(outside if path.name in {"project", "default"} else external)
    assert not (await jobs["manage_notebook"](kind="todo", action="create", text="New")).success
    assert external.read_text(encoding="utf-8") == "[]"


@pytest.mark.parametrize("allowed", [[], ["todos.json"], ["../escape"], ["~/.reme"], {"path": "project"}])
@pytest.mark.asyncio
async def test_invalid_permissions_fail_closed(jobs, tmp_path, allowed):
    """An unauthorized request cannot create source or transaction files."""
    response = await jobs["manage_notebook"](kind="todo", action="create", text="New", _allowed_paths=allowed)
    assert not response.success and not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("jobs", [{"project_dir": "planning/projects"}], indirect=True)
@pytest.mark.asyncio
async def test_custom_root_and_project_permission(jobs, tmp_path):
    """A request scoped to one project can read and write its four files."""
    allowed = {"_allowed_paths": ["planning/projects/default"]}
    idea = await call(jobs, "idea", action="create", text="Idea", **allowed)
    await call(jobs, "idea", action="archive", id=idea["id"], **allowed)
    task = await call(jobs, "todo", action="create", source_idea=idea["id"], **allowed)
    assert task["source_idea"] == idea["id"]
    assert (tmp_path / "planning/projects/default/todos.json").is_file()


@pytest.mark.parametrize("kind", ["todo", "idea"])
@pytest.mark.parametrize("files_only", [False, True])
@pytest.mark.asyncio
async def test_scoped_operations_ignore_unauthorized_projects_and_files(jobs, tmp_path, kind, files_only):
    """Scoped reads and writes work without exposing or changing other source files."""
    item = await call(jobs, kind, action="create", project="a", text="Authorized")
    private = await call(jobs, kind, action="create", project="b", text="Private")
    other_kind = "idea" if kind == "todo" else "todo"
    await call(jobs, other_kind, action="create", project="a", text="Other collection")
    private_path = tmp_path / f"project/b/{kind}s.json"
    private_path.write_text("Private source must not be opened\n", encoding="utf-8")
    untouched = {path: path.read_bytes() for path in (tmp_path / "project/b").iterdir()}
    paths = [f"project/a/{kind}s.json", f"project/a/{kind}s_archive.jsonl"] if files_only else ["project/a"]
    allowed = {"_allowed_paths": paths}

    assert (await call(jobs, kind, action="get", id=item["id"], **allowed))["text"] == "Authorized"
    await call(jobs, kind, action="update", id=item["id"], text="Updated", **allowed)
    await call(
        jobs,
        kind,
        action="update" if kind == "todo" else "archive",
        id=item["id"],
        **({"status": "closed"} if kind == "todo" else {}),
        **allowed,
    )
    assert (await call(jobs, kind, action="list", scope="archive", **allowed))["total"] == 1
    restored = await call(
        jobs,
        kind,
        action="update" if kind == "todo" else "restore",
        id=item["id"],
        **({"status": "pending"} if kind == "todo" else {}),
        **allowed,
    )
    assert restored["text"] == "Updated" and "closed_at" not in restored
    await call(jobs, kind, action="create", project="a", text="Another", **allowed)
    assert (await call(jobs, kind, action="list", scope="all", **allowed))["total"] == 2
    counts = {"todo_count": 0, "idea_count": 0, f"{kind}_count": 2}
    if not files_only:
        counts[f"{other_kind}_count"] = 1
    assert await call(jobs, kind, action="list_projects", **allowed) == {
        "items": [{"project": "a", **counts}],
        "total": 1,
    }
    for payload in (
        {"action": "list", "project": "b"},
        {"action": "get", "id": private["id"]},
        {"action": "update", "id": private["id"], "text": "Denied"},
        {"action": "update", "id": item["id"], "project": "b"},
    ):
        assert not (await jobs["manage_notebook"](kind=kind, **payload, **allowed)).success
    assert (await call(jobs, kind, action="get", id=item["id"], **allowed))["project"] == "a"
    assert all(path.read_bytes() == content for path, content in untouched.items())
    assert not (tmp_path / "project/.pending.json").exists()


@pytest.mark.parametrize("kind", ["todo", "idea"])
@pytest.mark.asyncio
async def test_file_grant_creates_only_the_authorized_source(jobs, tmp_path, kind):
    """First writes with an exact file grant do not initialize unauthorized collections."""
    relative = f"project/a/{kind}s.json"
    allowed = {"_allowed_paths": [relative]}
    item = await call(jobs, kind, action="create", project="a", text="Scoped creation", **allowed)
    assert (await call(jobs, kind, action="get", id=item["id"], **allowed))["text"] == "Scoped creation"
    assert {path.name for path in (tmp_path / "project/a").iterdir()} == {f"{kind}s.json"}


@pytest.mark.parametrize("allowed", [[], ["project/a", "../escape"], ["~/.reme"], {"path": "project/a"}])
@pytest.mark.asyncio
async def test_invalid_scopes_cannot_discover_existing_records(jobs, allowed):
    """Filtering a global query must never turn an invalid scope into unrestricted access."""
    item = await call(jobs, "todo", action="create", project="a", text="Protected")
    for action in ("list", "list_projects"):
        assert await call(jobs, "todo", action=action, _allowed_paths=allowed) == (
            {"items": [], "total": 0}
            if action == "list_projects"
            else {"items": [], "total": 0, "offset": 0, "limit": 20}
        )
    response = await jobs["manage_notebook"](kind="todo", action="get", id=item["id"], _allowed_paths=allowed)
    assert not response.success


@pytest.mark.asyncio
async def test_scoped_recovery_cannot_publish_an_unauthorized_destination(jobs, tmp_path, monkeypatch):
    """A restricted caller retains the entire interrupted transaction for authorized recovery."""
    item = await call(jobs, "todo", action="create", project="a", text="Move safely")
    publish = _store.NotebookStore._publish

    def interrupt(store, change):
        if change["path"].startswith("b/"):
            raise OSError("interrupted project move")
        publish(store, change)

    with monkeypatch.context() as patch:
        patch.setattr(_store.NotebookStore, "_publish", interrupt)
        assert not (await jobs["manage_notebook"](kind="todo", action="update", id=item["id"], project="b")).success
    root = tmp_path / "project"
    pending = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert root / ".pending.json" in pending
    response = await jobs["manage_notebook"](
        kind="todo",
        action="get",
        id=item["id"],
        _allowed_paths=["project/a"],
    )
    assert not response.success
    assert all(path.read_bytes() == content for path, content in pending.items())
    assert (await call(jobs, "todo", action="get", id=item["id"]))["project"] == "b"


def test_notebook_process_lease_rejects_a_second_writer(tmp_path):
    """The OS lease covers separate store instances, beyond asyncio path locks."""
    first = _store.NotebookStore(tmp_path, "project")
    second = _store.NotebookStore(tmp_path, "project")
    with first.lease(write=True):
        with pytest.raises(OSError):
            with second.lease(write=True):
                pytest.fail("second writer obtained the same workspace")


@pytest.mark.asyncio
async def test_cross_project_idea_links_survive_independent_moves(jobs):
    """Moving an Idea changes its membership while existing Todo links remain valid."""
    idea = await call(jobs, "idea", action="create", project="Research", text="Explore")
    task = await call(jobs, "todo", action="create", project="Release", text="Ship", source_idea=idea["id"])
    await call(jobs, "idea", action="update", id=idea["id"], project="Notes")
    await call(jobs, "idea", action="archive", id=idea["id"])
    assert await call(jobs, "todo", action="get", id=task["id"]) == task
    inherited = await call(jobs, "todo", action="create", source_idea=idea["id"])
    assert inherited["project"] == "notes" and inherited["text"] == "Explore"


@pytest.mark.asyncio
async def test_corrupt_archive_tail_is_preserved(jobs, tmp_path):
    """A malformed final line is user data to repair, not silently truncated history."""
    item = await call(jobs, "idea", action="create", text="Idea")
    await call(jobs, "idea", action="archive", id=item["id"])
    archive = tmp_path / "project/default/ideas_archive.jsonl"
    original = archive.read_bytes() + b'{"id":"incomplete"'
    archive.write_bytes(original)
    response = await jobs["manage_notebook"](kind="idea", action="list", scope="archive")
    assert not response.success and "incomplete" in response.answer
    assert archive.read_bytes() == original


def test_empty_read_keeps_a_consistent_snapshot(tmp_path):
    """A project appearing during an empty read is visible on the next request."""
    store = _store.NotebookStore(tmp_path, "project")
    with store.lease():
        (tmp_path / "project/other").mkdir(parents=True)
        assert not store.projects()
        assert not list(store.records("todos", project="other"))
    assert store.projects() == ["other"]


@pytest.mark.asyncio
async def test_filters_pagination_and_optional_fields(jobs):
    """Listing filters authoritative records and does not impose missing user fields."""
    first = await call(jobs, "todo", action="create", project="reme", text="实现接口")
    await call(jobs, "todo", action="create", project="reme", text="编写文档")
    other = await call(jobs, "todo", action="create", text="临时事项")
    assert other["project"] == "default" and "due_date" not in other
    await call(jobs, "todo", action="update", id=first["id"], status="in_progress", progress_text="API ready")
    result = await call(jobs, "todo", action="list", project="reme", offset=1, limit=1)
    assert result["total"] == 2 and len(result["items"]) == 1
    assert (await call(jobs, "todo", action="list", query="api READY"))["total"] == 1
    assert (await call(jobs, "todo", action="list", status="pending"))["total"] == 2
    assert (await call(jobs, "todo", action="list", project=""))["items"][0]["id"] == other["id"]
    assert (await call(jobs, "todo", action="list", offset=100))["items"] == []


@pytest.mark.asyncio
async def test_notebook_timeline_order_before_pagination(jobs):
    """Agenda pages follow due dates and archive edits preserve the closure order."""
    first = await call(jobs, "todo", action="create", text="First", due_date="2026-11-25")
    later = await call(jobs, "todo", action="create", text="Later", due_date="2026-12-04")
    undated = await call(jobs, "todo", action="create", text="Undated")
    for offset, task in enumerate((first, later, undated)):
        page = await call(jobs, "todo", action="list", offset=offset, limit=1)
        assert page["items"][0]["id"] == task["id"]

    for kind, records in (("todo", (first, later)), ("idea", None)):
        if records is None:
            records = [await call(jobs, kind, action="create", text=text) for text in ("First", "Later")]
        older, newer = (record["id"] for record in records)
        for identifier in (older, newer):
            if kind == "todo":
                await call(jobs, kind, action="update", id=identifier, status="closed")
            else:
                await call(jobs, kind, action="archive", id=identifier)
        await call(jobs, kind, action="update", id=older, text="First, edited")
        archive = await call(jobs, kind, action="list", scope="archive", limit=1)
        assert archive["items"][0]["id"] == newer


@pytest.mark.asyncio
async def test_source_idea_project_inheritance_and_explicit_default(jobs):
    """An omitted project inherits; an explicit blank chooses default instead of the source project."""
    idea = await call(jobs, "idea", action="create", project="reme", text="来源想法")
    inherited = await call(jobs, "todo", action="create", source_idea=idea["id"])
    explicit = await call(jobs, "todo", action="create", source_idea=idea["id"], project="")
    assert inherited["project"] == "reme" and explicit["project"] == "default"
    updated = await call(jobs, "todo", action="update", id=inherited["id"], text="修改正文")
    assert updated["project"] == "reme"


@pytest.mark.asyncio
async def test_concurrent_creates_and_progress_preserve_every_record(jobs):
    """Concurrent calls neither lose task creations nor overwrite progress notes."""
    tasks = await asyncio.gather(*(call(jobs, "todo", action="create", text=f"任务 {index}") for index in range(12)))
    identifier = tasks[0]["id"]
    await asyncio.gather(
        *(call(jobs, "todo", action="update", id=identifier, progress_text=f"进展 {index}") for index in range(12)),
    )
    assert (await call(jobs, "todo", action="list"))["total"] == 12
    result = await call(jobs, "todo", action="get", id=identifier)
    assert {note["text"] for note in result["progress"]} == {f"进展 {index}" for index in range(12)}


@pytest.mark.parametrize(
    "model,payload",
    [
        (TodoRequest, {"action": "create", "id": "caller-id", "text": "事项"}),
        (TodoRequest, {"action": "create"}),
        (TodoRequest, {"action": "list", "progress_text": "无效"}),
        (TodoRequest, {"action": "list", "limit": 101}),
        (TodoRequest, {"action": "list_projects", "project": "reme"}),
        (TodoRequest, {"action": "get"}),
        (TodoRequest, {"action": "update", "id": "t1"}),
        (TodoRequest, {"action": "update", "id": "t1", "text": None}),
        (TodoRequest, {"action": "update", "id": "t1", "status": "doing"}),
        (TodoRequest, {"action": "update", "id": "t1", "status": "done"}),
        (TodoRequest, {"action": "update", "id": "t1", "status": "pending", "close_note": "已完成"}),
        (TodoRequest, {"action": "update", "id": "t1", "status": "closed", "close_note": " "}),
        (TodoRequest, {"action": "update", "id": "t1", "progress_text": None}),
        (TodoRequest, {"action": "update", "id": "t1", "progress_time": "2026-11-18T10:00:00Z"}),
        (
            TodoRequest,
            {"action": "update", "id": "t1", "progress_text": "进展", "progress_time": "2026-11-18T10:00:00"},
        ),
        (IdeaRequest, {"action": "archive"}),
        (IdeaRequest, {"action": "create", "text": " "}),
        (IdeaRequest, {"action": "list", "status": "pending"}),
        (IdeaRequest, {"action": "list_projects"}),
        (IdeaRequest, {"action": "restore", "id": "i1", "text": "不能忽略"}),
    ],
)
def test_action_specific_requests_reject_ignored_or_invalid_fields(model, payload):
    """Each action rejects fields that would otherwise be ignored or misinterpreted."""
    with pytest.raises(ValidationError):
        model.model_validate({"kind": "todo" if model is TodoRequest else "idea", **payload})


@pytest.mark.asyncio
async def test_http_and_mcp_expose_both_jobs_and_preserve_unset_fields(jobs):
    """Actual transport calls preserve omitted fields and support explicit clearing."""
    context = jobs["manage_notebook"].app_context
    service = HttpService(app_context=context, web_enabled=False)
    app = SimpleNamespace(config=context.app_config, context=context)
    service.build_service(app)
    service.add_jobs(app)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=service.service),
        base_url="http://localhost",
    ) as client:
        response = await client.post("/manage_notebook", json={"kind": "idea", "action": "create", "text": "HTTP 想法"})
        assert response.status_code == 200 and response.json()["success"]
        idea = response.json()["answer"]
        assert idea["project"] == "default"
        response = await client.post(
            "/manage_notebook",
            json={"kind": "todo", "action": "create", "source_idea": idea["id"], "due_date": "2026-11-20"},
        )
        assert response.json()["success"]
        task = response.json()["answer"]
        response = await client.post(
            "/manage_notebook",
            json={"kind": "todo", "action": "update", "id": task["id"], "progress_text": "HTTP 追加进展"},
        )
        assert response.json()["success"]
        saved = response.json()["answer"]
        assert saved["due_date"] == "2026-11-20" and saved["source_idea"] == idea["id"]
        response = await client.post(
            "/manage_notebook",
            json={"kind": "todo", "action": "update", "id": task["id"], "due_date": None, "source_idea": None},
        )
        assert response.json()["success"]
        assert "due_date" not in response.json()["answer"] and "source_idea" not in response.json()["answer"]
        await call(jobs, "idea", action="archive", id=idea["id"])
        projects = {"items": [{"project": "default", "todo_count": 1, "idea_count": 1}], "total": 1}
        response = await client.post("/manage_notebook", json={"action": "list_projects"})
        assert response.json()["success"] and response.json()["answer"] == projects
    async with Client(service.mcp_server) as client:
        assert {tool.name for tool in await client.list_tools()} == {"manage_notebook"}
        result = await client.call_tool("manage_notebook", {"action": "list_projects"})
        assert result.structured_content == projects
        await client.call_tool(
            "manage_notebook",
            {"kind": "todo", "action": "create", "text": "MCP 任务", "due_date": "2026-11-20"},
        )
        task = (await call(jobs, "todo", action="list"))["items"][0]
        assert task["project"] == "default"
        await client.call_tool(
            "manage_notebook",
            {"kind": "todo", "action": "update", "id": task["id"], "progress_text": "MCP 追加进展"},
        )
        saved = await call(jobs, "todo", action="get", id=task["id"])
        assert saved["due_date"] == "2026-11-20" and len(saved["progress"]) == 1
        await client.call_tool(
            "manage_notebook",
            {
                "kind": "todo",
                "action": "update",
                "id": task["id"],
                "status": "closed",
                "close_note": "验收通过",
                "due_date": None,
            },
        )
        closed = await call(jobs, "todo", action="get", id=task["id"])
        assert closed["status"] == "closed" and closed["close_note"] == "验收通过" and "due_date" not in closed
        await client.call_tool(
            "manage_notebook",
            {"kind": "todo", "action": "update", "id": task["id"], "status": "closed", "close_note": None},
        )
        cleared = await call(jobs, "todo", action="get", id=task["id"])
        assert cleared["closed_at"] == closed["closed_at"] and "close_note" not in cleared


@pytest.mark.parametrize("backend", ["http", "mcp"])
@pytest.mark.asyncio
async def test_native_clients_send_action_as_job_payload(jobs, backend):
    """CLI client dispatch works with the same action-bearing jobs as direct tools."""
    context = jobs["manage_notebook"].app_context
    service = HttpService(app_context=context, web_enabled=False)
    app = SimpleNamespace(config=context.app_config, context=context)
    service.build_service(app)
    service.add_jobs(app)
    if backend == "http":
        client = HttpClient()
        client.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.service),
            base_url="http://localhost",
        )
    else:
        client = MCPClient(transport=service.mcp_server)
    async with client:
        chunks = [
            chunk
            async for chunk in client.call_job(
                "manage_notebook",
                {"kind": "todo", "action": "create", "text": "CLI 事项"},
            )
        ]
    assert chunks
    task = (await call(jobs, "todo", action="list"))["items"][0]
    assert task["text"] == "CLI 事项" and task["project"] == "default"
