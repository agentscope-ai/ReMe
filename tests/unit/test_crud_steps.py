# pylint: disable=too-many-lines
"""Tests for crud steps — the opaque-byte workspace_dir surface plus the
text-content ops (``read`` / ``write`` / ``edit``).

Every test drives a step directly against a freshly built
``LocalFileStore`` (embedding disabled, BM25 kept) with files seeded
on disk (and, where relevant, registered in the graph so retarget's
reverse-index lookup finds inbound edges). No app config, no HTTP
server — the step's ``workspace_path`` defaults to ``cwd()`` and tests
chdir into a tmpdir to scope the workspace.

Covers ``stat`` / ``list`` / ``download`` / ``move`` / ``delete``
plus the text ops ``read`` / ``write`` / ``edit`` (including non-md
degraded mode + encoding edge cases).

Frontmatter-only ops live in ``test_frontmatter_steps.py``. The
``upload`` step is a passive resource-ingest entry point with its own
bucket semantics — tests for it live in ``test_resource_steps.py``.

Path-shape contract (enforced by ``read`` / ``write`` / ``edit``):
``path=`` is workspace-relative by default. A bare path with no suffix
auto-appends ``.md``; non-``.md`` suffix is accepted in degraded mode.
Absolute paths are allowed when they resolve inside the workspace; paths
outside the workspace are rejected.
"""

# pylint: disable=protected-access,redefined-builtin

from contextlib import chdir as temp_chdir
import os
import tempfile
import threading
import warnings
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest

from reme.core.context import ApplicationContext
from reme.components.file_store import LocalFileStore
from reme.schema import FileNode
from reme.steps.file_io import (
    delete as crud_delete,
    edit as crud_edit,
    list as crud_list,
    move as crud_move,
    read as crud_read,
    stat as crud_stat,
    write as crud_write,
)
from reme.utils.documents.wikilink_handler import WikilinkHandler

warnings.filterwarnings("ignore", category=DeprecationWarning, module="jieba")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pkg_resources")


async def _make_store(files: dict[str, str] | None = None) -> LocalFileStore:
    """LocalFileStore seeded with files on disk + registered in the graph."""
    store = LocalFileStore(name="t", embedding_store="")
    await store.start()
    nodes: list[FileNode] = []
    for rel, content in (files or {}).items():
        abs_path = Path.cwd() / rel
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_text(content, encoding="utf-8")
        nodes.append(
            FileNode(
                path=rel,
                st_mtime=abs_path.stat().st_mtime,
                links=WikilinkHandler.extract_links(content, rel),
            ),
        )
    if nodes:
        await store.file_graph.upsert_nodes(nodes)
    return store


def _metadata(step) -> dict:
    return step.context.response.metadata


def _seed_md(workspace_dir: Path, rel: str, body: str) -> Path:
    target = workspace_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body, encoding="utf-8")
    return target


# ===========================================================================
# Direct unit tests: stat / list / download / move / delete
# ===========================================================================


# -- stat ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_stat_indexed_file():
    """stat reports size and mtime in its answer, plus metadata for an indexed file."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store({"topics/n.md": "---\nname: T\n---\nbody"})
        step = crud_stat.StatStep(file_store=store)
        await step(path="topics/n.md")
        payload = _metadata(step)
        assert payload["exists"] is True
        assert payload["type"] == "file"
        assert payload["size"] == (Path(tmp) / "topics/n.md").stat().st_size
        assert step.context.response.answer == (
            f"stat: topics/n.md (file, {payload['size']} bytes, mtime {payload['mtime']})"
        )
        assert payload["mime"].startswith("text/")
        assert payload["frontmatter"] == {"name": "T"}
        await store.close()


@pytest.mark.asyncio
async def test_stat_directory_wins_over_same_name_index():
    """stat prefers an existing directory over its same-name ``.md`` index.

    The daily layout keeps ``<daily_dir>/<date>/`` and its
    ``<daily_dir>/<date>.md`` index side by side; probing the bare date
    must report the directory, while the explicit ``.md`` still hits the file.
    """

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store(
            {
                "daily/2026-08-10/note.md": "---\nname: n\n---\nbody",
                "daily/2026-08-10.md": "---\nname: index\n---\nindex body",
            },
        )
        step = crud_stat.StatStep(file_store=store)
        await step(path="daily/2026-08-10")
        payload = _metadata(step)
        assert payload["exists"] is True
        assert payload["type"] == "dir"
        assert step.context.response.answer == f"stat: daily/2026-08-10 (dir, mtime {payload['mtime']})"
        assert payload["absolute_path"].endswith("2026-08-10")
        assert "resolved_path" not in payload

        step = crud_stat.StatStep(file_store=store)
        await step(path="daily/2026-08-10.md")
        payload = _metadata(step)
        assert payload["exists"] is True
        assert payload["type"] == "file"
        assert payload["frontmatter"] == {"name": "index"}
        await store.close()


@pytest.mark.asyncio
async def test_stat_shadowed_extensionless_reports_resolved_path():
    """When both ``LICENSE`` and ``LICENSE.md`` exist, ``stat path=LICENSE``
    resolves to the ``.md`` but discloses the substitution via ``resolved_path``.
    """

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        (Path(tmp) / "LICENSE").write_text("x" * 15, encoding="utf-8")
        (Path(tmp) / "LICENSE.md").write_text("y" * 12, encoding="utf-8")
        store = await _make_store()
        step = crud_stat.StatStep(file_store=store)
        await step(path="LICENSE")
        payload = _metadata(step)
        assert payload["exists"] is True
        assert payload["type"] == "file"
        assert payload["path"] == "LICENSE"
        assert payload["size"] == 12
        assert payload["mime"] == "text/markdown"
        assert payload["absolute_path"].endswith("LICENSE.md")
        assert payload["resolved_path"] == "LICENSE.md"
        await store.close()


@pytest.mark.asyncio
async def test_stat_extensionless_file_without_md_sibling():
    """An extension-less file with no ``.md`` sibling is reported as-is."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        (Path(tmp) / "LICENSE").write_text("x" * 15, encoding="utf-8")
        store = await _make_store()
        step = crud_stat.StatStep(file_store=store)
        await step(path="LICENSE")
        payload = _metadata(step)
        assert payload["exists"] is True
        assert payload["type"] == "file"
        assert payload["size"] == 15
        assert payload["absolute_path"].endswith("LICENSE")
        assert "resolved_path" not in payload
        await store.close()


@pytest.mark.asyncio
async def test_stat_missing_reports_probed_md_path():
    """stat on a missing suffix-less path reports the probed ``.md`` candidate."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        step = crud_stat.StatStep(file_store=store)
        await step(path="digest/missing")
        payload = _metadata(step)
        assert payload["exists"] is False
        assert payload["resolved_path"] == "digest/missing.md"
        assert "digest/missing.md" in str(step.context.response.answer)
        await store.close()


# -- list ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_lists_files(monkeypatch):
    """List workspace-relative paths without blocking HTTP and SSE on the event loop."""
    event_loop_thread = threading.get_ident()
    walk = crud_list.ListStep._walk_files

    def checked_walk(*args):
        assert threading.get_ident() != event_loop_thread
        return walk(*args)

    monkeypatch.setattr(crud_list.ListStep, "_walk_files", staticmethod(checked_walk))

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store(
            {
                "topics/a.md": "x",
                "topics/b.md": "y",
                "topics/sub/c.md": "z",
            },
        )
        step = crud_list.ListStep(file_store=store)
        await step(path="topics", recursive=True)
        payload = _metadata(step)
        assert set(payload["items"]) == {"topics/a.md", "topics/b.md", "topics/sub/c.md"}
        assert payload["count"] == 3
        answer = step.context.response.answer
        assert answer.startswith("Listed 3 file(s) under topics:\n")
        assert all(f"- {item}" in answer for item in payload["items"])
        _seed_md(Path(tmp), "topics/.internal/agent.md", "metadata")
        studio = crud_list.ListStep(file_store=store, include_hidden=False)
        await studio(path="topics", recursive=True)
        assert "topics/.internal/agent.md" not in _metadata(studio)["items"]
        await studio(path="topics", recursive=True, include_hidden=True)
        assert "topics/.internal/agent.md" in _metadata(studio)["items"]
        await store.close()


def test_list_formats_workspace_relative_windows_paths_as_posix():
    """Workspace-relative list results use the graph's portable path format."""
    workspace = PureWindowsPath("C:/workspace")
    files = [workspace / "topics" / "a.md"]

    assert crud_list.ListStep._format_relative(files, workspace) == ["topics/a.md"]


@pytest.mark.asyncio
async def test_list_empty_directory_has_explicit_answer():
    """list tells an LLM explicitly when the target directory has no files."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        (Path(tmp) / "topics").mkdir()
        step = crud_list.ListStep(file_store=store)
        await step(path="topics")
        assert step.context.response.answer == "No files found under topics."
        assert _metadata(step) == {"items": [], "count": 0}
        await store.close()


@pytest.mark.asyncio
async def test_list_respects_limit_and_non_recursive():
    """Non-recursive list ignores subdirs; limit caps the count."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store(
            {
                "topics/a.md": "x",
                "topics/b.md": "y",
                "topics/sub/c.md": "z",
            },
        )
        step = crud_list.ListStep(file_store=store)
        await step(path="topics", recursive=False, limit=1)
        payload = _metadata(step)
        assert payload["count"] == 1
        assert len(payload["items"]) == 1
        await store.close()


def test_list_can_sort_by_most_recent_modification():
    """Filtering precedes the limit so unrelated generated files cannot hide recent notes."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        older = _seed_md(root, "older.md", "old")
        newer = _seed_md(root, "newer.md", "new")
        generated = root / "newest.json"
        generated.write_text("{}", encoding="utf-8")
        os.utime(older, (100, 100))
        os.utime(newer, (200, 200))
        os.utime(generated, (300, 300))

        files = crud_list.ListStep._walk_files(
            root,
            recursive=True,
            limit=2,
            sort_by="mtime",
            extensions=frozenset({"md"}),
        )

        assert [path.name for path in files] == ["newer.md", "older.md"]


def test_studio_list_prunes_hidden_directories_before_limiting(tmp_path):
    """Agent caches must not displace visible documents from the sorted list."""
    shown = _seed_md(tmp_path, "notes/report.md", "visible")
    hidden = _seed_md(tmp_path, "notes/.cache/cache.md", "internal")
    _seed_md(tmp_path, ".codex/session.md", "internal")
    _seed_md(tmp_path, "notes/.draft.md", "internal")
    os.utime(hidden, (2_000_000_000, 2_000_000_000))
    walk = crud_list.ListStep._walk_files
    assert walk(tmp_path, True, 1, "mtime", include_hidden=False) == [shown]
    assert walk(tmp_path, True, 1, "mtime") == [hidden]


def test_list_mtime_sort_skips_files_deleted_during_scan(tmp_path):
    """A disappearing file does not fail the entire sorted listing."""
    existing = _seed_md(tmp_path, "existing.md", "content")

    class DisappearingEntry:
        """File-like entry removed before its metadata can be read."""

        suffix = ".md"

        @staticmethod
        def is_file():
            """Match the pre-fix scan that first observed a regular file."""
            return True

        @staticmethod
        def stat():
            """Simulate deletion between directory enumeration and metadata lookup."""
            raise FileNotFoundError("deleted during scan")

        @staticmethod
        def as_posix():
            """Return a deterministic path for sorting diagnostics."""
            return "disappearing.md"

    class Directory:
        """Directory-like source containing one stable and one vanished entry."""

        @staticmethod
        def iterdir():
            """Yield the test entries in filesystem enumeration order."""
            return iter((existing, DisappearingEntry()))

    files = crud_list.ListStep._walk_files(
        Directory(),
        recursive=False,
        limit=10,
        sort_by="mtime",
        extensions=frozenset({"md"}),
    )

    assert files == [existing]


# -- download ------------------------------------------------------------
#
# DownloadStep lives in reme_cc (the local plugin overlay), not reme
# main-line. See reme_cc/tests/ for its coverage.


# -- move ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_move_relocates_within_workspace():
    """move renames / relocates a file in place."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store({"daily/2026-05-18/foo/foo.md": "draft"})
        step = crud_move.MoveStep(file_store=store)
        await step(src_path="daily/2026-05-18/foo/foo.md", dst_path="knowledge/foo/foo.md")
        payload = _metadata(step)
        assert "error" not in payload
        assert not (Path(tmp) / "daily/2026-05-18/foo/foo.md").exists()
        assert (Path(tmp) / "knowledge/foo/foo.md").read_text(encoding="utf-8") == "draft"
        await store.close()


@pytest.mark.asyncio
async def test_move_refuses_overwrite_without_flag():
    """move refuses to clobber an existing dst_path unless overwrite=True."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store(
            {
                "a/x.md": "src",
                "b/x.md": "dst",
            },
        )
        step = crud_move.MoveStep(file_store=store)
        await step(src_path="a/x.md", dst_path="b/x.md")
        payload = _metadata(step)
        assert "destination exists" in payload.get("error", "")
        assert (Path(tmp) / "a/x.md").exists()
        await store.close()


@pytest.mark.asyncio
async def test_move_default_retargets_inbound_links():
    """move with retarget=True (default) rewrites inbound full-path [[src_path]] → [[dst_path]]."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store(
            {
                "daily/2026-05-18/draft/draft.md": "spec",
                # only the literal full-path form is retargeted by design;
                # short / no-ext forms are intentionally left alone.
                "knowledge/notes/notes.md": (
                    "see [[daily/2026-05-18/draft/draft.md]] and again " "[[daily/2026-05-18/draft/draft.md]] twice"
                ),
            },
        )
        step = crud_move.MoveStep(file_store=store)
        await step(
            src_path="daily/2026-05-18/draft/draft.md",
            dst_path="knowledge/draft/draft.md",
        )
        payload = _metadata(step)

        assert "error" not in payload
        assert payload["retarget"]["files_touched"] == 1
        assert payload["retarget"]["links_changed"] == 2

        notes = (Path(tmp) / "knowledge/notes/notes.md").read_text(encoding="utf-8")
        assert "[[daily/2026-05-18/draft/draft.md]]" not in notes
        assert notes.count("[[knowledge/draft/draft.md]]") == 2
        await store.close()


@pytest.mark.asyncio
async def test_move_opt_out_leaves_links_dangling():
    """retarget=False moves the file but leaves inbound references stale."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store(
            {
                "daily/2026-05-18/draft/draft.md": "spec",
                "knowledge/notes/notes.md": "see [[daily/2026-05-18/draft/draft.md]]",
            },
        )
        step = crud_move.MoveStep(file_store=store)
        await step(
            src_path="daily/2026-05-18/draft/draft.md",
            dst_path="knowledge/draft/draft.md",
            retarget=False,
        )
        payload = _metadata(step)

        assert "error" not in payload
        assert payload["retarget"] is None

        notes = (Path(tmp) / "knowledge/notes/notes.md").read_text(encoding="utf-8")
        # link UNCHANGED — caller opted out of retarget
        assert "[[daily/2026-05-18/draft/draft.md]]" in notes
        await store.close()


# -- delete --------------------------------------------------------------


@pytest.mark.asyncio
async def test_delete_removes_file():
    """delete hard-removes the file."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store({"knowledge/draft/draft.md": "x"})
        step = crud_delete.DeleteStep(file_store=store)
        await step(path="knowledge/draft/draft.md")
        payload = _metadata(step)
        assert payload.get("deleted") is True
        assert not (Path(tmp) / "knowledge/draft/draft.md").exists()
        await store.close()


@pytest.mark.asyncio
async def test_delete_missing_returns_error():
    """delete on a nonexistent path returns error rather than raising."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        step = crud_delete.DeleteStep(file_store=store)
        await step(path="knowledge/nope/nope.md")
        payload = _metadata(step)
        assert payload["error"] == "not found"
        await store.close()


@pytest.mark.asyncio
async def test_delete_reports_inbound_refs():
    """delete returns the inbound wikilink list (literal full-path matches only)."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store(
            {
                "knowledge/target/target.md": "doomed",
                "knowledge/a/a.md": "see [[knowledge/target/target.md]]",
                "knowledge/b/b.md": ("ref [[knowledge/target/target.md]] and again " "[[knowledge/target/target.md]]"),
                # short / no-ext forms are NOT counted by design
                "knowledge/c/c.md": "[[target]] and [[knowledge/target/target]]",
            },
        )
        step = crud_delete.DeleteStep(file_store=store)
        await step(path="knowledge/target/target.md")
        payload = _metadata(step)

        assert payload["deleted"] is True
        assert not (Path(tmp) / "knowledge/target/target.md").exists()
        # referencing files are untouched — agent decides what to do
        assert (Path(tmp) / "knowledge/a/a.md").read_text(encoding="utf-8") == ("see [[knowledge/target/target.md]]")

        inbound = payload["inbound"]
        paths = {item["path"] for item in inbound["by_file"]}
        assert paths == {"knowledge/a/a.md", "knowledge/b/b.md"}
        # a: 1 full-path ref; b: 2 full-path refs; c: not counted
        assert inbound["files_touched"] == 2
        assert inbound["links_total"] == 3
        await store.close()


@pytest.mark.asyncio
async def test_delete_folder_removes_tree():
    """delete on a directory hard-removes the whole subtree."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store(
            {
                "scratch/a.md": "alpha",
                "scratch/sub/b.md": "beta",
                "scratch/asset.bin": "blob",
                "keeper/k.md": "kept",
            },
        )
        step = crud_delete.DeleteStep(file_store=store)
        await step(path="scratch")
        payload = _metadata(step)
        assert payload["deleted"] is True
        assert payload["is_dir"] is True
        assert set(payload["deleted_files"]) == {
            "scratch/a.md",
            "scratch/sub/b.md",
            "scratch/asset.bin",
        }
        assert not (Path(tmp) / "scratch").exists()
        assert (Path(tmp) / "keeper/k.md").exists()
        await store.close()


@pytest.mark.asyncio
async def test_delete_folder_reports_only_external_inbound():
    """Inbound from inside the doomed folder is suppressed; outside refs surface."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store(
            {
                "doomed/a.md": "see [[doomed/b.md]]",  # internal — filtered out
                "doomed/b.md": "see [[doomed/a.md]]",  # internal — filtered out
                "outside/x.md": ("ext [[doomed/a.md]] and [[doomed/a.md]] plus [[doomed/b.md]]"),
                "outside/y.md": "another [[doomed/a.md]]",
            },
        )
        step = crud_delete.DeleteStep(file_store=store)
        await step(path="doomed")
        payload = _metadata(step)
        assert payload["deleted"] is True
        assert payload["is_dir"] is True
        assert not (Path(tmp) / "doomed").exists()
        # outside files survive untouched
        assert (Path(tmp) / "outside/x.md").exists()

        inbound = payload["inbound"]
        # external sources: x.md, y.md (deduped) → 2 files
        assert inbound["files_touched"] == 2
        # 2 refs to doomed/a.md from x + 1 ref from y + 1 ref to b from x = 4
        assert inbound["links_total"] == 4

        by_target = {row["target"]: row for row in inbound["by_target"]}
        assert set(by_target) == {"doomed/a.md", "doomed/b.md"}
        a_sources = {row["path"]: row["count"] for row in by_target["doomed/a.md"]["by_file"]}
        assert a_sources == {"outside/x.md": 2, "outside/y.md": 1}
        b_sources = {row["path"]: row["count"] for row in by_target["doomed/b.md"]["by_file"]}
        assert b_sources == {"outside/x.md": 1}
        await store.close()


@pytest.mark.asyncio
async def test_delete_folder_empty_has_no_inbound():
    """Empty folder delete reports zero deleted files and zero inbound."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        (Path(tmp) / "empty").mkdir()
        store = await _make_store()
        step = crud_delete.DeleteStep(file_store=store)
        await step(path="empty")
        payload = _metadata(step)
        assert payload["deleted"] is True
        assert payload["is_dir"] is True
        assert payload["deleted_files"] == []
        assert payload["inbound"]["files_touched"] == 0
        assert payload["inbound"]["links_total"] == 0
        assert not (Path(tmp) / "empty").exists()
        await store.close()


# ===========================================================================
# Direct unit tests: read / write / edit
# ===========================================================================


# -- read ----------------------------------------------------------------


async def _read(store: LocalFileStore, **kwargs):
    """Run a ReadStep against ``store`` and return its response."""
    step = crud_read.ReadStep(file_store=store)
    await step(**kwargs)
    return step.context.response


async def _write(store: LocalFileStore, **kwargs):
    """Run a WriteStep against ``store`` and return its response."""
    step = crud_write.WriteStep(file_store=store)
    await step(**kwargs)
    return step.context.response


async def _edit(store: LocalFileStore, **kwargs):
    """Run an EditStep against ``store`` and return its response."""
    step = crud_edit.EditStep(file_store=store)
    await step(**kwargs)
    return step.context.response


@pytest.mark.asyncio
async def test_read_accepts_relative_extensionless_and_workspace_absolute_paths():
    """All supported workspace path spellings return the same Markdown body."""
    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        body = "# Recipe\n\nMix flour and water.\n"
        target = _seed_md(Path(tmp), "Templates/Recipe.md", body)
        store = await _make_store()
        for path in ("Templates/Recipe.md", "Templates/Recipe", str(target.resolve())):
            response = await _read(store, path=path)
            assert response.success is True
            assert "# Recipe" in str(response.answer)
            assert "flour and water" in str(response.answer)
        await store.close()


@pytest.mark.asyncio
async def test_file_io_ops_reject_outside_workspace_path():
    """CRUD steps reject paths outside the workspace without side effects."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        outside_path = "/etc/passwd"
        _seed_md(Path(tmp), "target.md", "body\n")
        store = await _make_store({"target.md": "body\n"})

        write_resp = await _write(store, path=outside_path, content="evil")
        assert write_resp.success is False

        edit_resp = await _edit(store, path=outside_path, old_string="root", new_string="evil")
        assert edit_resp.success is False

        read_resp = await _read(store, path=outside_path)
        assert read_resp.success is False

        stat_step = crud_stat.StatStep(file_store=store)
        await stat_step(path=outside_path)
        assert stat_step.context.response.success is False

        list_step = crud_list.ListStep(file_store=store)
        await list_step(path=outside_path)
        assert list_step.context.response.success is False

        delete_step = crud_delete.DeleteStep(file_store=store)
        await delete_step(path=outside_path)
        assert delete_step.context.response.success is False
        assert (Path(tmp) / "target.md").exists()

        move_step = crud_move.MoveStep(file_store=store)
        await move_step(src_path=outside_path, dst_path="moved.md")
        assert move_step.context.response.success is False

        await store.close()


@pytest.mark.asyncio
async def test_read_non_md_degraded():
    """Paths whose suffix is not `.md` are read in compatibility mode."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        _seed_md(Path(tmp), "data/foo.txt", "plain-text body\n")
        store = await _make_store()
        resp = await _read(store, path="data/foo.txt")
        assert resp.success is True
        assert "plain-text body" in str(resp.answer)
        await store.close()


@pytest.mark.asyncio
async def test_read_missing_file():
    """Reading a non-existent file should fail with a clear error."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        resp = await _read(store, path="NotThere.md")
        assert resp.success is False
        assert "does not exist" in str(resp.answer).lower()
        await store.close()


@pytest.mark.asyncio
async def test_read_start_after_end():
    """start_line > end_line is invalid."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        _seed_md(Path(tmp), "Range.md", "a\nb\nc\n")
        store = await _make_store()
        resp = await _read(store, path="Range.md", start_line=3, end_line=1)
        assert resp.success is False
        assert "start_line" in str(resp.answer)
        await store.close()


@pytest.mark.asyncio
async def test_read_trailing_newline_does_not_inflate_total_lines():
    """A trailing '\\n' must not count as an extra line (small-file path).

    ``line1\\nline2\\nline3\\n`` is 3 lines, matching both the large-file
    path (line-by-line iteration) and the indexer's chunker. Before the fix,
    ``content.split("\\n")`` counted the trailing empty element too, so the
    boundary message reported 4 and start_line=4 (one past real EOF) was
    silently accepted instead of rejected.
    """

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        _seed_md(Path(tmp), "Short.md", "line1\nline2\nline3\n")
        store = await _make_store()

        resp = await _read(store, path="Short.md", start_line=99)
        assert resp.success is False
        assert "exceeds file length (3 lines)" in str(resp.answer)

        past_eof = await _read(store, path="Short.md", start_line=4)
        assert past_eof.success is False
        assert "exceeds file length (3 lines)" in str(past_eof.answer)

        in_range = await _read(store, path="Short.md", start_line=3)
        assert in_range.success is True
        assert str(in_range.answer).strip() == "line3"

        await store.close()


@pytest.mark.asyncio
async def test_read_truncation():
    """A file larger than DEFAULT_MAX_BYTES triggers truncation with a continuation notice."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        # Seed > DEFAULT_MAX_BYTES (50 KiB) so the default truncation kicks in.
        body = "\n".join(f"line {i}" for i in range(8000)) + "\n"
        _seed_md(Path(tmp), "Big.md", body)
        store = await _make_store()
        resp = await _read(store, path="Big.md")
        assert resp.success is True
        assert "truncated" in str(resp.answer)
        assert "start_line=" in str(resp.answer)
        await store.close()


@pytest.mark.asyncio
async def test_read_empty_path_rejected():
    """An empty `path` should be rejected."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        resp = await _read(store, path="")
        assert resp.success is False
        assert "required" in str(resp.answer).lower()
        await store.close()


@pytest.mark.asyncio
async def test_read_format_session_injected_false_disables_yaml_true():
    """Runtime-injected ``read_step_format_session=False`` takes precedence
    over a YAML-true config — existence check, not truthiness."""

    from agentscope.message import Msg

    m = Msg(name="user", role="user", content=[{"type": "text", "text": "hello world"}])
    jsonl_body = m.model_dump_json() + "\n"

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        session_path = Path(tmp) / "session" / "dialog" / "s.jsonl"
        session_path.parent.mkdir(parents=True, exist_ok=True)
        session_path.write_text(jsonl_body, encoding="utf-8")

        store = await _make_store()

        # YAML config read_step_format_session=True, no injection → formatting active.
        step = crud_read.ReadStep(file_store=store, read_step_format_session=True)
        await step(path="session/dialog/s.jsonl")
        assert "[user @" in str(step.context.response.answer)

        # Same YAML config, but runtime injects False → must disable formatting.
        step = crud_read.ReadStep(file_store=store, read_step_format_session=True)
        await step(path="session/dialog/s.jsonl", read_step_format_session=False)
        assert "[user @" not in str(step.context.response.answer)

        await store.close()


@pytest.mark.asyncio
async def test_read_format_session_with_non_normalized_session_dir():
    """Session formatting recognizes a normalized target when config contains ``./``."""

    from agentscope.message import Msg

    m = Msg(name="user", role="user", content=[{"type": "text", "text": "hello world"}])
    jsonl_body = m.model_dump_json() + "\n"

    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        session_path = workspace / "sessions" / "dialog" / "s.jsonl"
        session_path.parent.mkdir(parents=True, exist_ok=True)
        session_path.write_text(jsonl_body, encoding="utf-8")

        app_context = ApplicationContext(workspace_dir=str(workspace.resolve()), session_dir="./sessions")
        step = crud_read.ReadStep(app_context=app_context, read_step_format_session=True)
        step.file_store = SimpleNamespace(workspace_path=workspace)
        await step(path="sessions/dialog/s.jsonl")

        assert "[user @" in str(step.context.response.answer)


# -- write / edit --------------------------------------------------------


@pytest.mark.asyncio
async def test_write_creates_nested_parents_and_only_supported_frontmatter():
    """Create nested parents while writing supported fields and ignoring unrelated extras."""
    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        assert not (Path(tmp) / "Notes").exists()
        response = await _write(
            store,
            path="Notes/nested/A.md",
            name="Greetings",
            description="a friendly hello note",
            content="# Hello",
            title="ignored",
            author="ignored",
            tags='["x","y"]',
        )
        assert response.success is True
        assert "Wrote" in str(response.answer)
        on_disk = (Path(tmp) / "Notes/nested/A.md").read_text(encoding="utf-8")
        assert on_disk.startswith("---\n"), on_disk
        assert "name: Greetings" in on_disk
        assert "description: a friendly hello note" in on_disk
        assert "# Hello" in on_disk
        assert "title:" not in on_disk
        assert "author:" not in on_disk
        assert "tags:" not in on_disk
        await store.close()


@pytest.mark.asyncio
async def test_write_rejects_invalid_path_components():
    """`resolve_path` validates each segment with the same rules as daily-note slugs:
    Windows reserved chars / device names / trailing-dot (also blocks `..` traversal)."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        for bad in (
            "CON.md",  # Windows-reserved device name (with extension)
            "Notes/AUX",  # device name in a sub-segment
            "Notes/foo<bar.md",  # invalid char `<`
            "../escape.md",  # path-traversal attempt
            "Notes/ trim.md",  # leading whitespace
            "lpt9.md",  # case-insensitive device name match
        ):
            resp = await _write(store, path=bad, content="x")
            assert resp.success is False, f"expected reject for {bad!r}, got success"
        # Sanity: no `Notes/` directory got created from any of the bad attempts.
        assert not (Path(tmp) / "Notes").exists()
        await store.close()


@pytest.mark.asyncio
async def test_write_no_suffix_autoappends_md():
    """`path` with no suffix gets `.md` appended."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        resp = await _write(store, path="Notes/My", content="x")
        assert resp.success is True
        assert (Path(tmp) / "Notes/My.md").exists()
        await store.close()


@pytest.mark.asyncio
async def test_write_overwrites_with_notice():
    """Writing into an existing path overwrites the file and surfaces a system notice."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        _seed_md(Path(tmp), "Existing.md", "old\n")
        store = await _make_store()
        resp = await _write(store, path="Existing.md", content="new")
        assert resp.success is True
        assert "Wrote" in str(resp.answer)
        assert "already existed" in str(resp.answer)
        assert "overwritten" in str(resp.answer)
        on_disk = (Path(tmp) / "Existing.md").read_text(encoding="utf-8")
        assert "new" in on_disk and "old" not in on_disk, on_disk
        await store.close()


@pytest.mark.asyncio
async def test_write_no_frontmatter_when_all_empty():
    """When both `name` and `description` are empty strings, the file is body-only.

    The CLI schema declares them required, but the step is intentionally lenient
    so manual calls without these fields don't fail catastrophically."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        resp = await _write(store, path="Plain.md", name="", description="", content="# Hello")
        assert resp.success is True
        on_disk = (Path(tmp) / "Plain.md").read_text(encoding="utf-8")
        assert not on_disk.startswith("---"), on_disk
        assert "# Hello" in on_disk
        await store.close()


@pytest.mark.asyncio
async def test_write_only_description_present():
    """Step is lenient: providing only `description` works; missing `name` is skipped."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        resp = await _write(store, path="OnlyDesc.md", description="just a description", content="body")
        assert resp.success is True
        on_disk = (Path(tmp) / "OnlyDesc.md").read_text(encoding="utf-8")
        assert on_disk.startswith("---\n"), on_disk
        assert "description: just a description" in on_disk
        assert "name:" not in on_disk
        await store.close()


@pytest.mark.asyncio
async def test_edit_global_replace():
    """`edit` replaces every occurrence of `old` with `new`."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        _seed_md(Path(tmp), "E.md", "foo bar foo\nfoo\n")
        store = await _make_store()
        resp = await _edit(store, path="E.md", old="foo", new="qux")
        assert resp.success is True
        assert "3" in str(resp.answer)  # 3 replacements
        assert (Path(tmp) / "E.md").read_text(encoding="utf-8") == "qux bar qux\nqux\n"
        await store.close()


@pytest.mark.asyncio
async def test_edit_old_not_found():
    """`old` absent in the file → success=False."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        _seed_md(Path(tmp), "E.md", "hello world\n")
        store = await _make_store()
        resp = await _edit(store, path="E.md", old="absent", new="x")
        assert resp.success is False
        assert "not found" in str(resp.answer).lower()
        assert (Path(tmp) / "E.md").read_text(encoding="utf-8") == "hello world\n"
        await store.close()


@pytest.mark.asyncio
async def test_edit_missing_file():
    """Editing a non-existent file should fail."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        resp = await _edit(store, path="NotThere.md", old="x", new="y")
        assert resp.success is False
        assert "does not exist" in str(resp.answer).lower()
        await store.close()


@pytest.mark.asyncio
async def test_edit_skips_frontmatter():
    """A match present in both front matter and body is replaced only in the body."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        body = (
            "---\n"
            "name: alpha\n"
            "description: alpha-doc\n"
            "---\n"
            "intro paragraph mentioning alpha and alpha again.\n"
        )
        _seed_md(Path(tmp), "WithFM.md", body)
        store = await _make_store()
        resp = await _edit(store, path="WithFM.md", old="alpha", new="beta")
        assert resp.success is True
        assert "2" in str(resp.answer)  # 2 body occurrences only
        on_disk = (Path(tmp) / "WithFM.md").read_text(encoding="utf-8")
        # Front matter untouched.
        assert "name: alpha" in on_disk, on_disk
        assert "description: alpha-doc" in on_disk, on_disk
        # Body fully rewritten.
        assert "beta and beta" in on_disk, on_disk
        assert "alpha and alpha" not in on_disk, on_disk
        await store.close()


@pytest.mark.asyncio
async def test_edit_match_only_in_frontmatter_fails():
    """If `old` appears ONLY inside front matter, edit reports not-found and writes nothing."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        body = "---\nname: secret\ndescription: nope\n---\nplain body without the keyword.\n"
        _seed_md(Path(tmp), "FMOnly.md", body)
        store = await _make_store()
        resp = await _edit(store, path="FMOnly.md", old="secret", new="leaked")
        assert resp.success is False
        assert "not found" in str(resp.answer).lower()
        # File untouched.
        assert (Path(tmp) / "FMOnly.md").read_text(encoding="utf-8") == body
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    ["----\nname: TODO\n----\nbody\n", '{\n"name": "TODO"\n}\nbody\n'],
    ids=["four-dash-yaml", "json"],
)
async def test_edit_match_only_in_other_frontmatter_fails(source):
    """Headers frontmatter.loads() accepts beyond three-dash YAML stay protected and byte-identical."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        target = Path(tmp) / "Meta.md"
        target.write_bytes(source.encode("utf-8"))
        store = await _make_store()
        resp = await _edit(store, path="Meta.md", old="TODO", new="done")
        assert resp.success is False
        assert "not found" in str(resp.answer).lower()
        assert target.read_bytes() == source.encode("utf-8")
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,expected",
    [
        ("----\nname: a # owner\n----\n\nbody TODO\n", "----\nname: a # owner\n----\n\nbody done\n"),
        ('{\n"name": "a",  "n": 1.10\n}\nbody TODO\n', '{\n"name": "a",  "n": 1.10\n}\nbody done\n'),
    ],
    ids=["four-dash-yaml", "json"],
)
async def test_edit_keeps_other_frontmatter_as_written(source, expected):
    """A body edit under a four-dash YAML or JSON header writes that header back unchanged."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        target = Path(tmp) / "Meta.md"
        target.write_bytes(source.encode("utf-8"))
        store = await _make_store()
        resp = await _edit(store, path="Meta.md", old="TODO", new="done")
        assert resp.success is True, resp.answer
        assert target.read_bytes() == expected.encode("utf-8")
        await store.close()


@pytest.mark.asyncio
async def test_edit_keeps_frontmatter_as_written():
    """A body edit leaves the front matter exactly as written: order, comments, quoting and scalar text."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        header = (
            "---\n"
            "name: standup\n"
            "# kept for the calendar sync\n"
            "meeting_time: 12:30\n"
            "version: 1.10\n"
            "ticket: 0755\n"
            "description: 'Weekly sync'\n"
            "---\n"
            "\n"
        )
        _seed_md(Path(tmp), "Standup.md", header + "Notes: TODO\n")
        store = await _make_store()
        resp = await _edit(store, path="Standup.md", old="TODO", new="done")
        assert resp.success is True
        on_disk = (Path(tmp) / "Standup.md").read_text(encoding="utf-8")
        assert on_disk == header + "Notes: done\n"
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,old,new,expected",
    [
        (
            "﻿---\r\nname: a\r\n---\r\n\r\nbody TODO\r\n",
            "TODO",
            "done",
            "﻿---\r\nname: a\r\n---\r\n\r\nbody done\n",
        ),
        ("---\n---\nbody TODO\n", "TODO", "done", "---\n---\nbody done\n"),
        ("---\nSection one\n---\nSection two\n", "Section one", "Part one", "---\nPart one\n---\nSection two\n"),
        ("---\nk: v\n---\n\nhello\n", "hello", "", "---\nk: v\n---\n"),
    ],
    ids=["bom-crlf", "empty-header", "horizontal-rules", "empty-body"],
)
async def test_edit_frontmatter_edge_cases(source, old, new, expected):
    """Header detection follows frontmatter.loads(); only a mapping (or nothing) is treated as front matter."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        target = Path(tmp) / "Edge.md"
        target.write_bytes(source.encode("utf-8"))
        store = await _make_store()
        resp = await _edit(store, path="Edge.md", old=old, new=new)
        assert resp.success is True, resp.answer
        assert target.read_bytes() == expected.encode("utf-8")
        await store.close()


@pytest.mark.asyncio
async def test_edit_keeps_leading_indentation_without_frontmatter():
    """Without front matter the body starts at byte 0, so an indented first line keeps its indent."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        _seed_md(Path(tmp), "Setup.md", "    pip install reme\n\nSee TODO\n")
        store = await _make_store()
        resp = await _edit(store, path="Setup.md", old="TODO", new="done")
        assert resp.success is True
        assert (Path(tmp) / "Setup.md").read_text(encoding="utf-8") == "    pip install reme\n\nSee done\n"
        await store.close()


@pytest.mark.asyncio
async def test_edit_rejects_invalid_frontmatter():
    """A header that is not valid YAML still fails the edit and leaves the file alone."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        body = "---\nname: [unclosed\n---\nbody TODO\n"
        _seed_md(Path(tmp), "Broken.md", body)
        store = await _make_store()
        resp = await _edit(store, path="Broken.md", old="TODO", new="done")
        assert resp.success is False
        assert "failed to parse frontmatter" in str(resp.answer)
        assert (Path(tmp) / "Broken.md").read_text(encoding="utf-8") == body
        await store.close()


# -- non-markdown degraded mode + encoding edge cases --------------------


@pytest.mark.asyncio
async def test_write_non_md_skips_frontmatter():
    """Writing to a non-md path skips name/description and emits a recommendation notice."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        store = await _make_store()
        resp = await _write(
            store,
            path="data/notes.txt",
            name="Greetings",
            description="should be ignored",
            content="# Hello",
        )
        assert resp.success is True
        assert "Wrote" in str(resp.answer)
        assert "non-markdown" in str(resp.answer).lower()
        on_disk = (Path(tmp) / "data/notes.txt").read_text(encoding="utf-8")
        assert not on_disk.startswith("---"), on_disk
        assert "name: Greetings" not in on_disk
        assert on_disk == "# Hello"
        await store.close()


@pytest.mark.asyncio
async def test_edit_non_md_full_text():
    """Editing a non-md path operates on the full file body (no frontmatter parsing)."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        # A YAML-looking header that would otherwise be stripped as frontmatter.
        body = "---\nname: keep-me\n---\nfoo bar foo\n"
        _seed_md(Path(tmp), "data/code.txt", body)
        store = await _make_store()
        resp = await _edit(store, path="data/code.txt", old="keep-me", new="replaced")
        assert resp.success is True
        assert "1" in str(resp.answer)
        assert "non-markdown" in str(resp.answer).lower()
        on_disk = (Path(tmp) / "data/code.txt").read_text(encoding="utf-8")
        assert "name: replaced" in on_disk, on_disk
        assert "foo bar foo" in on_disk, on_disk
        await store.close()


@pytest.mark.asyncio
async def test_read_non_utf8_encoding():
    """A GBK-encoded legacy file (e.g. CN-Windows CSV) is decoded via the GBK fallback."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        target = Path(tmp) / "data.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        text = "姓名,职业\n你好世界,工程师\n"
        target.write_bytes(text.encode("gbk"))
        store = await _make_store()
        resp = await _read(store, path="data.csv")
        assert resp.success is True
        assert "你好世界" in str(resp.answer)
        await store.close()


@pytest.mark.asyncio
async def test_edit_preserves_gbk_encoding():
    """Editing a GBK file keeps the file encoded in GBK after the rewrite."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        target = Path(tmp) / "notes.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        text = "原始内容,占位\n" * 20
        target.write_bytes(text.encode("gbk"))
        store = await _make_store()
        resp = await _edit(store, path="notes.csv", old="原始内容", new="替换后")
        assert resp.success is True
        raw = target.read_bytes()
        # File still decodes as GBK (would raise if we'd silently converted to UTF-8).
        decoded = raw.decode("gbk")
        assert "替换后" in decoded and "原始内容" not in decoded
        await store.close()


@pytest.mark.asyncio
async def test_read_utf8_bom():
    """Reading a UTF-8 file with BOM strips the BOM transparently."""

    with tempfile.TemporaryDirectory() as tmp, temp_chdir(tmp):
        target = Path(tmp) / "bom.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"\xef\xbb\xbfhello world\n")
        store = await _make_store()
        resp = await _read(store, path="bom.txt")
        assert resp.success is True
        assert "hello world" in str(resp.answer)
        assert "﻿" not in str(resp.answer)
        await store.close()
