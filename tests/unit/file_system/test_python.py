import asyncio
import shlex

import pytest

from reme.components.file_system import CallScope
from reme.schema.python_execution import PythonRequest
from reme.schema.shell import ShellRequest

pytestmark = pytest.mark.asyncio


async def test_python_orchestrates_file_tools_and_shell_search(filesystem, scope):
    code = """
reme.write('remefs://digest/a.md', 'TODO one\\nTODO two\\nTODO three\\n')
search = reme.grep("TODO", "remefs://digest/a.md")
assert [match.line for match in search.matches] == [1, 2, 3]
count = len(search.matches)
doc = reme.read('remefs://digest/a.md')
reme.edit('remefs://digest/a.md', 'one', 'updated', expected_version=doc.version)
reme.write('remefs://digest/result.json', str(count))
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
        PythonRequest(code="reme.write('remefs://digest/large.md', '中' * 80000); print('ok')"), scope=scope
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
assert reme.read('remefs://digest/asset.txt').content == 'workspace asset'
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
    code = "reme.write('remefs://digest/saved.md','saved'); " "reme.write('remefs://resource/forbidden.md','bad')"
    result = await filesystem.python(PythonRequest(code=code), scope=scope)
    assert result.exit_code != 0 and result.model_dump(mode="json")["changed_paths"] == ["remefs://digest/saved.md"]
    restricted = CallScope.from_config(read_paths=["remefs://digest"], ops=[])
    result = await filesystem.python(PythonRequest(code="reme.read('remefs://digest/saved.md')"), scope=restricted)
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


async def test_python_never_offers_recursive_interpreters(filesystem, scope):
    result = await filesystem.python(
        PythonRequest(
            code=(
                "assert not hasattr(reme, 'shell') and not hasattr(reme, 'python')\n"
                "reme.command('python', ['-c', 'print(1)'])"
            )
        ),
        scope=scope,
    )
    assert result.exit_code != 0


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
reme.write("remefs://digest/a.py", "TODO")
reme.write("remefs://digest/b.md", "TODO")
print(len(reme.grep("TODO", "remefs://digest").matches))
print(len(reme.grep("TODO", "remefs://digest", glob="*.md").matches))
"""
    result = await filesystem.python(PythonRequest(code=code), scope=scope)
    assert result.exit_code == 0 and result.stdout.splitlines() == ["2", "1"], result
