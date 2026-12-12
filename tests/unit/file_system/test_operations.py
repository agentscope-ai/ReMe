import asyncio
import codecs
import os

import pytest
from pydantic import ValidationError

from reme.components.file_system import CallScope
from reme.schema.file_system import FileSystemError
from reme.schema.shell import EditRequest, ReadRequest, ShellRequest, WriteRequest


@pytest.mark.asyncio
async def test_shared_typed_operations_preserve_exact_text_and_versions(filesystem, scope):
    text = "---\r\ntitle: 中文\r\n---\r\nhello | $(literal)\r\n"
    created = await filesystem.write(WriteRequest(path="remefs://digest/a.md", content=text), scope=scope)
    doc = await filesystem.read(ReadRequest(path="remefs://digest/a.md"), scope=scope)
    assert doc.content == text and doc.version == created.version
    edited = await filesystem.edit(
        EditRequest(path="remefs://digest/a.md", old="hello", new="world", expected_version=doc.version),
        scope=scope,
    )
    with pytest.raises(FileSystemError, match="version changed"):
        await filesystem.edit(
            EditRequest(path="remefs://digest/a.md", old="world", new="stale", expected_version=doc.version),
            scope=scope,
        )
    assert edited.version != doc.version
    with pytest.raises(FileSystemError, match="already exists"):
        await filesystem.write(WriteRequest(path="remefs://digest/a.md", content="bad"), scope=scope)


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding,bom", [("utf-8", codecs.BOM_UTF8), ("utf-16-le", codecs.BOM_UTF16_LE)])
async def test_edit_and_append_preserve_bom_encoding_and_crlf(filesystem, scope, encoding, bom):
    path = filesystem.workspace_path / "digest/a.md"
    path.write_bytes(bom + "你好 old\r\n".encode(encoding))
    doc = await filesystem.read(ReadRequest(path="remefs://digest/a.md"), scope=scope)
    assert doc.content == "你好 old\r\n"
    assert doc.encoding == encoding
    await filesystem.edit(EditRequest(path="remefs://digest/a.md", old="old", new="new"), scope=scope)
    await filesystem.write(WriteRequest(path="remefs://digest/a.md", content="尾部", mode="append"), scope=scope)
    assert path.read_bytes() == bom + "你好 new\r\n尾部".encode(encoding)


@pytest.mark.asyncio
async def test_concurrent_appends_do_not_lose_updates(filesystem, scope):
    filesystem.limits.max_concurrent_calls = 32

    async def append(number):
        return await filesystem.write(
            WriteRequest(path="remefs://digest/a.md", content=f"{number}\n", mode="append"), scope=scope
        )

    await asyncio.gather(*(append(number) for number in range(24)))
    doc = await filesystem.read(ReadRequest(path="remefs://digest/a.md"), scope=scope)
    assert sorted(map(int, doc.content.splitlines())) == list(range(24))


@pytest.mark.asyncio
async def test_text_redirect_and_tee_appends_share_the_same_lock(filesystem, scope):
    filesystem.limits.max_concurrent_calls = 32

    async def append(number):
        if number % 3 == 0:
            await filesystem.write(
                WriteRequest(path="remefs://digest/a.md", content=f"{number}\n", mode="append"), scope=scope
            )
        else:
            cmd = (
                f"echo {number} >> remefs://digest/a.md"
                if number % 3 == 1
                else f"echo {number} | tee -a remefs://digest/a.md"
            )
            result = await filesystem.shell(ShellRequest(cmd=cmd), scope=scope)
            assert result.exit_code == 0, result

    await asyncio.gather(*(append(number) for number in range(12)))
    assert sorted(map(int, (filesystem.workspace_path / "digest/a.md").read_text().splitlines())) == list(range(12))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", ["/tmp/escape", "../escape", "remefs://digest/../escape", "~/escape", "C:/escape", "a\\b", ""]
)
async def test_paths_fail_closed(filesystem, scope, path):
    with pytest.raises((FileSystemError, ValidationError)):
        await filesystem.write(WriteRequest(path=path, content="bad"), scope=scope)


@pytest.mark.asyncio
async def test_scope_is_per_call_and_restrictions_cannot_expand_it(filesystem, scope):
    with pytest.raises(FileSystemError):
        await filesystem.write(WriteRequest(path="remefs://resource/a.md", content="bad"), scope=scope)
    for restriction in ([], "remefs://digest", ["../"], [1]):
        restricted = scope.restrict(restriction)
        with pytest.raises(FileSystemError):
            await filesystem.write(WriteRequest(path="remefs://digest/a.md", content="bad"), scope=restricted)
    restricted = scope.restrict(["remefs://digest/private"])
    assert [str(grant.path) for grant in restricted.read_paths] == ["remefs://digest/private"]
    assert not restricted.allows("remefs://daily/a.md")
    with pytest.raises(FileSystemError):
        CallScope.from_config(read_paths=["remefs://digest"], write_paths=["remefs://resource"])


@pytest.mark.asyncio
async def test_symlink_files_and_ancestors_cannot_escape(filesystem, scope, tmp_path):
    external = tmp_path.parent / (tmp_path.name + "-outside")
    external.mkdir()
    (external / "secret.md").write_text("secret")
    try:
        (tmp_path / "digest/link").symlink_to(external, target_is_directory=True)
        (tmp_path / "digest/file.md").symlink_to(external / "secret.md")
    except OSError:
        if os.name == "nt":
            pytest.skip("creating symlinks requires Windows developer mode or administrator privileges")
        raise
    for path in ("remefs://digest/link/secret.md", "remefs://digest/file.md"):
        with pytest.raises(FileSystemError):
            await filesystem.read(ReadRequest(path=path), scope=scope)
    with pytest.raises(FileSystemError):
        await filesystem.write(WriteRequest(path="remefs://digest/link/new.md", content="bad"), scope=scope)
    assert not (external / "new.md").exists()


@pytest.mark.asyncio
async def test_navigation_does_not_leak_unauthorized_link_names(filesystem, scope, tmp_path):
    try:
        (tmp_path / "private-link-name").symlink_to(tmp_path / "digest", target_is_directory=True)
    except OSError:
        if os.name == "nt":
            pytest.skip("symlink creation requires Windows privileges")
        raise
    result = await filesystem.shell(ShellRequest(cmd="ls remefs://"), scope=scope)
    assert result.exit_code == 0 and "private-link-name" not in result.stdout


@pytest.mark.asyncio
async def test_read_truncation_never_turns_into_a_partial_edit(filesystem, scope):
    filesystem.limits.max_output_bytes = 10
    text = "a\n" * 30
    await filesystem.write(WriteRequest(path="remefs://digest/a.md", content=text), scope=scope)
    result = await filesystem.read(ReadRequest(path="remefs://digest/a.md"), scope=scope)
    assert result.truncated and len(result.content.encode()) <= 10
    await filesystem.edit(EditRequest(path="remefs://digest/a.md", old="a", new="b", replace_all=True), scope=scope)
    assert (filesystem.workspace_path / "digest/a.md").read_text() == "b\n" * 30
