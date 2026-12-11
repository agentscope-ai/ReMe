import asyncio
import shutil
import sys

import pytest

from reme.components.file_system import CallScope
from reme.schema.python_execution import PythonRequest

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="POSIX isolation"),
    pytest.mark.skipif(
        not shutil.which("sandbox-exec" if sys.platform == "darwin" else "bwrap"),
        reason="native Python isolation helper is not installed",
    ),
]


async def test_python_orchestrates_shared_operations_and_pages_search(filesystem, scope):
    code = """
reme.write('digest/a.md', 'TODO one\\nTODO two\\nTODO three\\n')
page = reme.rg('TODO', limit=1)
count = len(page.matches)
while page.next_cursor:
    page = reme.rg(cursor=page.next_cursor, limit=1)
    count += len(page.matches)
doc = reme.read('digest/a.md')
reme.edit('digest/a.md', 'one', 'updated', expected_version=doc.version)
reme.write('digest/result.json', str(count))
print(count)
"""
    result = await filesystem.python(PythonRequest(code=code), scope=scope)
    assert result.exit_code == 0, result
    assert result.stdout == "3\n"
    assert result.changed_paths == ["digest/a.md", "digest/result.json"]
    assert filesystem.engine.native.active_streams == 0


async def test_large_rpc_content_uses_bounded_chunks(filesystem, scope):
    result = await filesystem.python(
        PythonRequest(code="reme.write('digest/large.md', '中' * 80000); print('ok')"), scope=scope
    )
    assert result.exit_code == 0, result
    assert (filesystem.workspace_path / "digest/large.md").read_text() == "中" * 80000


async def test_child_keeps_the_configured_python_environment(filesystem, scope):
    result = await filesystem.python(PythonRequest(code="import sys; print(sys.prefix)"), scope=scope)
    assert result.exit_code == 0, result
    assert result.stdout.strip() == sys.prefix


async def test_os_files_and_network_cannot_bypass_proxy(filesystem, scope, tmp_path):
    (tmp_path / "digest/secret.md").write_text("private")
    code = f"open({str(tmp_path / 'digest/secret.md')!r}).read()"
    result = await filesystem.python(PythonRequest(code=code), scope=scope)
    assert result.exit_code != 0 and "PermissionError" in result.stderr
    result = await filesystem.python(
        PythonRequest(code="import socket; socket.create_connection(('127.0.0.1', 1), timeout=.1)"), scope=scope
    )
    assert result.exit_code != 0


async def test_python_rejects_hidden_ops_and_keeps_completed_writes_on_error(filesystem, scope):
    code = "reme.write('digest/saved.md','saved'); reme.write('resource/forbidden.md','bad')"
    result = await filesystem.python(PythonRequest(code=code), scope=scope)
    assert result.exit_code != 0 and result.changed_paths == ["digest/saved.md"]
    restricted = CallScope.from_config(read_paths=["digest"], ops=[])
    result = await filesystem.python(PythonRequest(code="reme.read('digest/saved.md')"), scope=restricted)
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


async def test_timeout_closes_unfinished_search_pages(filesystem, scope):
    (filesystem.workspace_path / "digest/a.md").write_text("TODO\n" * 100)
    code = "page = reme.rg('TODO', limit=1)\nwhile True: pass"
    result = await filesystem.python(PythonRequest(code=code, execution_timeout=0.2), scope=scope)
    assert result.exit_code == 124
    assert not filesystem._active
    assert filesystem.engine.native.active_streams == filesystem.engine.native.allocated_bytes == 0
