"""URI contracts, storage isolation and native permission integration."""

import asyncio
import os
from dataclasses import replace

import pytest
from pydantic import ValidationError

from reme.components.file_system import CallScope
from reme.components.storage import LocalStorage
from tests.unit.file_system_support import open_filesystem
from reme.components.file_system.runtime.context import PathGrant
from reme.core.context import ApplicationContext, RuntimeContext
from reme.schema.file_path import BackendPath, RemePath
from reme.schema.file_system import FileSystemError
from reme.schema.shell import EditRequest, ReadRequest, ShellRequest, WriteRequest
from reme.steps.file_system import ReadStep, WriteStep


@pytest.mark.parametrize(
    "raw,canonical",
    [
        ("remefs://", "remefs://"),
        ("remefs://digest/", "remefs://digest"),
        ("remefs://a%62.md", "remefs://ab.md"),
        ("remefs://中文 1.md", "remefs://%E4%B8%AD%E6%96%87%201.md"),
        ("remefs://a%23b%3fc%25", "remefs://a%23b%3Fc%25"),
        ("remefs://%252e%252e", "remefs://%252e%252e"),
    ],
)
def test_uri_round_trip_has_one_canonical_identity(raw, canonical):
    path = RemePath.parse(raw)
    assert str(path) == canonical
    assert RemePath.parse(canonical) == path
    assert ReadRequest(path=raw).model_dump(mode="json")["path"] == canonical


@pytest.mark.parametrize(
    "raw",
    [
        "digest/a.md",
        ".",
        "/tmp/a",
        "C:/a",
        "~/a",
        "file://workspace/a",
        "remefs:///a",
        "remefs://%7E/private",
        "remefs://C%3A/files",
        "remefs://a?query",
        "remefs://a#fragment",
        "remefs://a?",
        "remefs://./a",
        "remefs://a/../b",
        "remefs://a//b",
        "remefs:///",
        "remefs://%2e%2e/a",
        "remefs://a%2fb",
        "remefs://a%5cb",
        "remefs://%00",
        "remefs://%0a",
        "remefs://%ff",
        "remefs://%x1",
        "remefs://a\nb",
        "remefs://" + "a" * 4096,
    ],
)
def test_invalid_uris_fail_in_both_domain_and_request_validation(raw):
    with pytest.raises(FileSystemError):
        RemePath.parse(raw)
    with pytest.raises(ValidationError):
        ReadRequest(path=raw)


def test_path_construction_and_relationships_cannot_bypass_validation():
    root = RemePath(("digest",))
    path = root.child("a.md")
    assert path.parent == root and path.relative_to(root) == ("a.md",)
    assert not RemePath(("other", *path.parts)).is_within(root)
    assert not RemePath(("digest-private",)).is_within(root)
    for construct in (
        lambda: RemePath(("..",)),
        lambda: root.child("../a"),
        lambda: BackendPath(("/tmp",)),
        lambda: replace(path, parts=("\0",)),
    ):
        with pytest.raises(FileSystemError):
            construct()


def test_grant_intersection_preserves_exact_paths():
    root = RemePath.parse("remefs://digest")
    file = root.child("a.md")
    scope = CallScope(read_paths=[root], write_paths=[root]).restrict([PathGrant(file, False)])
    assert scope.allows(file, write=True)
    assert not scope.allows(file.child("hidden"))
    assert scope.allows(root, navigation=True)
    assert not scope.allows(RemePath(("other", *file.parts)))


@pytest.mark.asyncio
async def test_same_uri_is_relative_to_each_bound_storage(tmp_path):
    context = ApplicationContext(workspace_dir=str(tmp_path))
    scope = CallScope(read_paths=["remefs://"], write_paths=["remefs://"])
    for label in ("left", "right"):
        async with open_filesystem(app_context=context, storage_options={"path": label}) as fs:
            await fs.write(WriteRequest(path="remefs://a.md", content=label), scope=scope)
            result = await fs.shell(ShellRequest(cmd="cat remefs://a.md"), scope=scope)
            assert result.stdout == label
    assert (tmp_path / "left/a.md").read_text() == "left"
    assert (tmp_path / "right/a.md").read_text() == "right"


@pytest.mark.asyncio
async def test_read_only_binding_cannot_be_overridden_by_scope(tmp_path):
    context = open_filesystem(app_context=ApplicationContext(workspace_dir=str(tmp_path)), read_only=True)
    scope = CallScope(read_paths=["remefs://"], write_paths=["remefs://"])
    async with context as fs:
        with pytest.raises(FileSystemError, match="read-only"):
            await fs.write(WriteRequest(path="remefs://a", content="bad"), scope=scope)
    assert not (tmp_path / "a").exists()


@pytest.mark.asyncio
async def test_native_framework_restrictions_are_translated_without_expanding_access(filesystem, tmp_path):
    (tmp_path / "digest/a.md").write_text("allowed")
    step = ReadStep(file_system=filesystem, read_paths=["remefs://digest"])
    for restriction in (["digest/a.md"], [tmp_path / "digest/a.md"]):
        response = await step(RuntimeContext(path="remefs://digest/a.md", _allowed_paths=restriction))
        assert response.success and response.answer["content"] == "allowed"
    for restriction in ([], ["../"], ["~"], [123], "digest", ["remefs://digest"]):
        response = await step(RuntimeContext(path="remefs://digest/a.md", _allowed_paths=restriction))
        assert not response.success
    restriction = await filesystem.storage.map_workspace_paths(["digest/a.md"])
    assert restriction == (PathGrant(RemePath.parse("remefs://digest/a.md"), False),)
    writer = WriteStep(file_system=filesystem, read_paths=["remefs://digest"], write_paths=["remefs://digest"])
    response = await writer(
        RuntimeContext(path="remefs://digest/other.md", content="bad", _allowed_paths=["digest/a.md"])
    )
    assert not response.success and not (tmp_path / "digest/other.md").exists()


@pytest.mark.asyncio
async def test_uri_globs_and_text_arguments_keep_separate_meanings(filesystem, scope, tmp_path):
    (tmp_path / "digest/a b.md").write_text("TODO one\n", newline="\n")
    (tmp_path / "digest/c.md").write_text("TODO two\n", newline="\n")
    (tmp_path / "digest/a.dot.txt").write_text("encoded dot")
    for cmd, expected in (
        ("cat remefs://digest/*.md", "TODO one\nTODO two\n"),
        ("cat remefs://digest/a%20b.md", "TODO one\n"),
        ("cat remefs://digest/a%2E*.txt", "encoded dot"),
        ("rg -n TODO.* remefs://digest/a%20b.md", "1:TODO one\n"),
        ("echo remefs://digest/*.md", "remefs://digest/*.md\n"),
        ("printf '%s' '*.md'", "*.md"),
        ("basename remefs://digest/a%20b.md .md", "a b\n"),
        ("dirname remefs://", "remefs://\n"),
        ("find remefs://digest -name '*.md' -print0 | xargs -0 cat", "TODO one\nTODO two\n"),
    ):
        result = await filesystem.shell(ShellRequest(cmd=cmd), scope=scope)
        assert result.exit_code == 0, result
        if cmd.startswith("find "):
            assert sorted(result.stdout.splitlines()) == sorted(expected.splitlines())
        else:
            assert result.stdout == expected, result
    result = await filesystem.shell(ShellRequest(cmd="ls"), scope=scope)
    assert result.exit_code == 0 and "digest/" in result.stdout
    result = await filesystem.shell(ShellRequest(cmd="ls ."), scope=scope)
    assert result.error["code"] == "invalid_path"
    if os.name != "nt":
        (tmp_path / "digest/*literal.md").write_text("literal")
        result = await filesystem.shell(ShellRequest(cmd="cat remefs://digest/%2Aliteral.md"), scope=scope)
        assert result.stdout == "literal"
        result = await filesystem.shell(ShellRequest(cmd="cat remefs://digest/%2A*.md"), scope=scope)
        assert result.stdout == "literal"


@pytest.mark.asyncio
async def test_storage_startup_failure_closes_opened_resources_and_engine(tmp_path):
    closed = []

    class FailingStorage(LocalStorage):
        async def _start(self):
            await super()._start()
            raise RuntimeError("storage unavailable")

        async def _close(self):
            closed.append(self._root_fd)
            await super()._close()

    fs = FailingStorage(app_context=ApplicationContext(workspace_dir=str(tmp_path)))
    with pytest.raises(RuntimeError, match="unavailable"):
        await fs.start()
    assert len(closed) == 1 and closed[0] is not None
    assert not fs.is_started and fs._root_fd is None
    assert not hasattr(fs, "engine")


def test_local_storage_root_cannot_escape_workspace(tmp_path):
    context = ApplicationContext(workspace_dir=str(tmp_path))
    for root in ("../outside", "/tmp/outside", "a/../b", "~/files", "C:/files"):
        with pytest.raises((ValueError, FileSystemError)):
            LocalStorage(app_context=context, path=root)


@pytest.mark.asyncio
async def test_case_aliases_are_rejected_when_native_volume_has_them(filesystem, scope, tmp_path):
    (tmp_path / "digest/Mixed.md").write_text("secret")
    if not (tmp_path / "digest/mixed.md").exists():
        pytest.skip("native filesystem is case-sensitive")
    with pytest.raises(FileSystemError) as error:
        await filesystem.read(ReadRequest(path="remefs://digest/mixed.md"), scope=scope)
    assert error.value.code == "path_alias_not_allowed"


@pytest.mark.asyncio
async def test_component_io_uses_one_concurrency_limit(tmp_path):
    import threading

    fs = LocalStorage(app_context=ApplicationContext(workspace_dir=str(tmp_path)), max_concurrent_operations=1)
    async with fs:
        entered = threading.Event()
        async with fs._io_slots:
            task = asyncio.create_task(fs._io(entered.set))
            await asyncio.sleep(0)
            assert not task.done() and not entered.is_set()
        await task
        assert entered.is_set()


@pytest.mark.asyncio
async def test_backend_without_versions_reads_but_cannot_edit_existing_files(filesystem, scope, tmp_path, monkeypatch):
    (tmp_path / "digest/a.md").write_text("original")
    backend = filesystem.storage
    original_stat = backend.stat

    async def without_version(path):
        return replace(await original_stat(path), version=None)

    async def read_without_version(path):
        assert isinstance(path, BackendPath)
        yield b"original"

    monkeypatch.setattr(backend, "stat", without_version)
    monkeypatch.setattr(backend, "read_bytes", read_without_version)
    doc = await filesystem.read(ReadRequest(path="remefs://digest/a.md"), scope=scope)
    assert doc.version is None
    for request, operation in (
        (WriteRequest(path="remefs://digest/a.md", content="new", mode="append"), filesystem.write),
        (EditRequest(path="remefs://digest/a.md", old="original", new="bad"), filesystem.edit),
    ):
        with pytest.raises(FileSystemError) as error:
            await operation(request, scope=scope)
        assert error.value.code == "unsupported_operation"
    assert (tmp_path / "digest/a.md").read_text() == "original"


@pytest.mark.asyncio
async def test_native_restrictions_map_to_a_local_component_subdirectory(tmp_path):
    context = ApplicationContext(workspace_dir=str(tmp_path))
    async with open_filesystem(app_context=context, storage_options={"path": "files"}) as fs:
        (tmp_path / "files/a.md").write_text("allowed")
        step = ReadStep(file_system=fs, read_paths=["remefs://"])
        for allowed in ([tmp_path], ["files"], ["files/a.md"]):
            result = await step(RuntimeContext(path="remefs://a.md", _allowed_paths=allowed))
            assert result.success and result.answer["content"] == "allowed"
        for allowed in (["a.md"], ["files/../a.md"], ["~/files"], [123]):
            result = await step(RuntimeContext(path="remefs://a.md", _allowed_paths=allowed))
            assert not result.success
