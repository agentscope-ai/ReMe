import asyncio
import shlex

import pytest

from reme.components.file_system import CallScope
from reme.schema.python_execution import FILE_METHODS, PythonConfig, PythonRequest
from reme.schema.shell import ShellRequest

pytestmark = pytest.mark.asyncio


async def test_python_orchestrates_file_tools_and_shell_search(filesystem, scope):
    code = r"""
p = 'remefs://digest/a.md'
reme.tee(p, stdin='TODO one\nTODO two\nTODO three\n', create_only=True)
search = reme.grep("TODO", p)
assert [match.line for match in search.matches] == [1, 2, 3]
count = len(search.matches)
version = reme.stat(p).version
updated = reme.sed("s/one/updated/", p)
assert reme.head(p, n=1).text == "TODO one\n"
reme.tee(p, stdin=updated.text, expected_version=version)
assert reme.cat(p).text == "TODO updated\nTODO two\nTODO three\n"
reme.tee('remefs://digest/result.json', stdin=str(count), create_only=True)
print(count)
"""
    result = await filesystem.python(PythonRequest(code=code), scope=scope)
    assert result.exit_code == 0, result
    assert result.stdout == "3\n"
    assert result.model_dump(mode="json")["changed_paths"] == [
        "remefs://digest/a.md",
        "remefs://digest/result.json",
    ]
    assert filesystem.engine.native.active_streams == 0


async def test_large_utf8_write_through_wasm_bridge(filesystem, scope):
    result = await filesystem.python(
        PythonRequest(code="out = reme.tee('remefs://digest/large.md', stdin='中' * 80000); assert out.truncated"),
        scope=scope,
    )
    assert result.exit_code == 0, result
    assert (filesystem.workspace_path / "digest/large.md").read_text(encoding="utf-8") == "中" * 80000


@pytest.mark.parametrize("entry", ["python", "shell"])
async def test_sandbox_isolates_host_and_keeps_workspace_tools(
    filesystem, scope, tmp_path, tmp_path_factory, monkeypatch, entry
):
    asset = tmp_path / "digest" / "asset.txt"
    asset.write_text("workspace asset")
    external = tmp_path_factory.mktemp("host-data") / "external.txt"
    external.write_text("host only")
    monkeypatch.setenv("REME_TEST_PRIVATE_VALUE", "host-only")

    def disconnect(reader, writer):
        writer.close()

    async with await asyncio.start_server(disconnect, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        code = f"""
import os, sys
assert sys.platform == 'wasi'
assert os.getenv('REME_TEST_PRIVATE_VALUE') is None
assert reme.cat('remefs://digest/asset.txt').text == 'workspace asset'
for path in ({str(asset)!r}, {str(external)!r}):
    for mode in ('rb', 'wb'):
        try:
            open(path, mode)
        except OSError:
            pass
        else:
            raise AssertionError((path, mode))
try:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.connect(('127.0.0.1', {port}))
except (ImportError, OSError, NotImplementedError, AttributeError):
    pass
else:
    raise AssertionError('host loopback reachable')
print('isolated')
"""
        if entry == "python":
            reply = await filesystem.python(PythonRequest(code=code), scope=scope)
        else:
            reply = await filesystem.shell(ShellRequest(cmd="python -c " + shlex.quote(code)), scope=scope)
    assert reply.exit_code == 0, reply
    assert reply.stdout == "isolated\n"
    assert asset.read_text() == "workspace asset"
    assert external.read_text() == "host only"


async def test_shell_passes_binary_stdin_to_sandbox(filesystem, scope):
    result = await filesystem.shell(
        ShellRequest(cmd="""printf abc | python -c 'import sys; print(sys.stdin.buffer.read().hex())'"""),
        scope=scope,
    )
    assert result.exit_code == 0 and result.stdout == "616263\n"


async def test_python_rejects_hidden_ops_and_keeps_completed_writes_on_error(filesystem, scope):
    code = (
        "reme.tee('remefs://digest/saved.md', stdin='saved')\nreme.tee('remefs://resource/forbidden.md', stdin='bad')"
    )
    result = await filesystem.python(PythonRequest(code=code), scope=scope)
    assert result.exit_code != 0 and result.model_dump(mode="json")["changed_paths"] == ["remefs://digest/saved.md"]
    restricted = CallScope.from_config(read_paths=["remefs://digest"], ops=[])
    result = await filesystem.python(PythonRequest(code="reme.cat('remefs://digest/saved.md')"), scope=restricted)
    assert result.exit_code != 0
    result = await filesystem.python(PythonRequest(code="print(sum(range(10)))"), scope=restricted)
    assert result.exit_code == 0 and result.stdout == "45\n"


async def test_python_timeout_output_limit_and_close_do_not_leave_work(filesystem, scope):
    result = await filesystem.python(PythonRequest(code="while True: pass", execution_timeout=0.05), scope=scope)
    assert result.exit_code == 124 and result.timed_out
    filesystem.limits.max_output_bytes = 256
    result = await filesystem.python(PythonRequest(code="print('x' * 10000)"), scope=scope)
    assert result.exit_code == 2 and result.error["code"] == "limit_exceeded"
    task = asyncio.create_task(filesystem.python(PythonRequest(code="while True: pass"), scope=scope))
    await asyncio.sleep(0.05)
    await filesystem.close()
    result = await task
    assert result.exit_code == 130 and not filesystem._active


async def test_python_only_exposes_named_methods_even_for_direct_rpc(filesystem, scope):
    code = f"""
assert {{name for name in dir(reme) if not name.startswith('_')}} == {set(FILE_METHODS)!r}
for name in ('read', 'write', 'edit', 'command', 'shell', 'python'):
    assert not hasattr(reme, name)
    try:
        reme._invoke(name, {{"name": "python", "argv": ["-c", "print(1)"]}})
    except ReMeOperationError as e:
        assert e.code == 'permission_denied'
    else:
        raise AssertionError(name)
"""
    result = await filesystem.python(PythonRequest(code=code), scope=scope)
    assert result.exit_code == 0, result
    for name in ("read", "write", "edit", "command"):
        with pytest.raises(ValueError, match="unknown python.exposed_ops"):
            PythonConfig(exposed_ops=[name])


async def test_command_results_and_arguments_match_shell(filesystem, scope):
    code = r"""
p = "remefs://digest/测试 文件 $1.md"
q = "remefs://digest/copy.md"
reme.tee(p, stdin="one\ntwo\n")
reme.tee(p, stdin=b"three\n", append=True)
assert reme.head(p, n=1).text == "one\n"
assert reme.tail(p, n=1).stdout == b"three\n"
assert reme.cat(p, number=True).text.splitlines()[0].split() == ["1", "one"]
assert reme.sed("2,3p", p, quiet=True).text == "two\nthree\n"
assert reme.sed("s/one/1/", stdin=reme.cat(p).text).text == "1\ntwo\nthree\n"
assert reme.sort(stdin=reme.cat(p).stdout).text == "one\nthree\ntwo\n"
for args in ({}, {"path": p, "stdin": ""}):
    try:
        reme.sed("s/one/1/", **args)
    except ValueError:
        pass
    else:
        raise AssertionError(args)
reme.touch(q)
reme.cp(p, q, overwrite=True)
assert reme.cat(q).text == reme.cat(p).text
reme.tee(q, stdin="changed")
reme.mv(q, p, overwrite=True)
assert reme.cat(p).text == "changed"
"""
    result = await filesystem.python(PythonRequest(code=code), scope=scope)
    assert result.exit_code == 0, result


async def test_truncated_output_cannot_be_used_as_complete_text(filesystem, scope):
    filesystem.limits.max_output_bytes = 256
    code = """
p = "remefs://digest/long.txt"
reme.tee(p, stdin="a" * 300)
for result in (reme.cat(p), reme.sed("s/a/b/g", p)):
    assert result.truncated and len(result.stdout) == 256
    try:
        reme.tee(p, stdin=result.text)
    except ValueError:
        pass
    else:
        raise AssertionError("truncated text was written")
assert reme.read_bytes(p) == b"a" * 300
"""
    result = await filesystem.python(PythonRequest(code=code), scope=scope)
    assert result.exit_code == 0, result


async def test_sandbox_cannot_start_host_process(filesystem, scope):
    result = await filesystem.python(PythonRequest(code="import subprocess; subprocess.run(['whoami'])"), scope=scope)
    assert result.exit_code != 0 and result.stderr


async def test_consecutive_scripts_get_fresh_guests(filesystem, scope):
    first = await filesystem.python(PythonRequest(code="import builtins; builtins.private_value = 73"), scope=scope)
    assert first.exit_code == 0, first
    second = await filesystem.python(
        PythonRequest(code="import builtins; print(hasattr(builtins, 'private_value'))"), scope=scope
    )
    assert second.exit_code == 0 and second.stdout == "False\n"


async def test_guest_memory_limit(filesystem, scope):
    result = await filesystem.python(PythonRequest(code="bytearray(512 * 1024 * 1024)"), scope=scope)
    assert result.exit_code != 0 and "MemoryError" in result.stderr


async def test_missing_worker_fails_closed(filesystem, scope, tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing-worker"))
    response = await filesystem.python(PythonRequest(code="print('ran user code')"), scope=scope)
    assert response.error["code"] == "sandbox_error"
    assert response.stdout == ""


async def test_pipeline_enforces_process_slots_and_releases_them(filesystem, scope):
    filesystem.limits.max_concurrent_calls = 1
    result = await filesystem.shell(ShellRequest(cmd="python -c 'pass' | python -c 'pass'"), scope=scope)
    assert result.error and result.error["code"] == "busy"
    single = await filesystem.shell(ShellRequest(cmd="python -c 'print(7)'"), scope=scope)
    assert single.exit_code == 0 and single.stdout == "7\n"


async def test_grep_searches_text_by_default_and_preserves_explicit_globs(filesystem, scope):
    code = """
reme.tee("remefs://digest/a.py", stdin="TODO")
reme.tee("remefs://digest/b.md", stdin="TODO")
print(len(reme.grep("TODO", "remefs://digest").matches))
print(len(reme.grep("TODO", "remefs://digest", glob="*.md").matches))
"""
    result = await filesystem.python(PythonRequest(code=code), scope=scope)
    assert result.exit_code == 0 and result.stdout.splitlines() == ["2", "1"], result
