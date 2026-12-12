import asyncio
import threading
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reme.components.file_system import CallScope
from reme.components.file_system.runtime import engine as engine_module
from reme.components.file_system.runtime.context import ExecutionContext
from reme.schema.file_system import FileSystemError
from reme.schema.shell import EngineConfig, ShellRequest


@pytest.fixture
def native_calls(filesystem, monkeypatch):
    calls = defaultdict(list)
    original = filesystem.engine.step

    async def counted(function, *args):
        calls[function.__name__].append(args)
        return await original(function, *args)

    monkeypatch.setattr(filesystem.engine, "step", counted)
    return calls


@pytest.mark.asyncio
async def test_preflight_and_pipeline_reuse_validation(filesystem, scope, native_calls, monkeypatch):
    parse = Mock(wraps=filesystem.registry.parse)
    monkeypatch.setattr(filesystem.registry, "parse", parse)
    request = ShellRequest(cmd="printf '%s\\n' b a | sort | sort")
    for invocation in range(1, 3):
        result = await filesystem.shell(request, scope=scope)
        assert result.exit_code == 0 and result.stdout == "a\nb\n"
        assert len(native_calls["validate"]) == invocation * 2
        assert len(native_calls["open"]) == invocation * 3
        assert parse.call_count == invocation * 2
    assert filesystem.engine.native.active_streams == filesystem.engine.native.allocated_bytes == 0


@pytest.mark.asyncio
async def test_loop_plans_share_validation_and_keep_fresh_stream_state(filesystem, scope, native_calls):
    for name in ("a", "b"):
        (filesystem.workspace_path / f"digest/{name}.md").write_text("record\n", newline="\n")
    request = ShellRequest(
        cmd="for p in remefs://digest/a.md remefs://digest/b.md; " "do awk '{s+=1} END {print s}' $p; done"
    )
    result = await filesystem.shell(request, scope=scope)
    assert result.exit_code == 0 and result.stdout == "1\n1\n"
    assert len(native_calls["validate"]) == 1
    assert len(native_calls["open"]) == 2


@pytest.mark.asyncio
async def test_reused_validation_still_checks_each_path(filesystem, native_calls):
    (filesystem.workspace_path / "digest/a.md").write_text("allowed\n", newline="\n")
    (filesystem.workspace_path / "daily/private.md").write_text("secret\n", newline="\n")
    request = ShellRequest(cmd="for p in remefs://digest/a.md remefs://daily/private.md; do sed -n '1p' $p; done")
    result = await filesystem.shell(request, scope=CallScope.from_config(read_paths=["remefs://digest"]))
    assert result.exit_code == 2 and result.error["code"] == "permission_denied"
    assert result.stdout == "allowed\n"
    assert len(native_calls["validate"]) == 1


@pytest.mark.asyncio
async def test_concurrent_validation_is_shared_but_limits_and_arguments_are_distinct(filesystem, scope, native_calls):
    call = ExecutionContext(filesystem, scope, 5)
    config = {"program": "BEGIN {print 1}"}
    await asyncio.gather(*(filesystem.engine.validate("awk", config, call) for _ in range(8)))
    assert len(native_calls["validate"]) == 1
    await filesystem.engine.validate("awk", {"program": "BEGIN {print 2}"}, call)
    assert len(native_calls["validate"]) == 2
    call.limits = call.limits.model_copy(update={"max_program_bytes": 4})
    with pytest.raises(FileSystemError):
        await filesystem.engine.validate("awk", config, call)
    assert len(native_calls["validate"]) == 3
    assert filesystem.engine.native.active_streams == filesystem.engine.native.allocated_bytes == 0


@pytest.mark.asyncio
async def test_cancel_during_native_open_closes_the_allocated_stream(filesystem, scope, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = filesystem.engine.step

    async def delayed(function, *args):
        if function.__name__ != "open":
            return await original(function, *args)

        def allocate(*values):
            stream = function(*values)
            entered.set()
            assert release.wait(5)
            return stream

        return await original(allocate, *args)

    monkeypatch.setattr(filesystem.engine, "step", delayed)
    task = asyncio.create_task(filesystem.shell(ShellRequest(cmd="seq 1"), scope=scope))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0.01)
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert filesystem.engine.native.active_streams == filesystem.engine.native.allocated_bytes == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [None, "operation", "feature"])
async def test_startup_checks_capabilities_without_version_fields(monkeypatch, missing):
    original = engine_module.importlib.import_module
    native = original("reme_engine")
    info = SimpleNamespace(
        supported_operations=engine_module.OPERATIONS - ({"search"} if missing == "operation" else set()),
        supported_features=() if missing == "feature" else ("file_computation",),
    )
    module = SimpleNamespace(engine_info=lambda: info, RemeEngine=native.RemeEngine)
    monkeypatch.setattr(
        engine_module.importlib, "import_module", lambda name: module if name == "reme_engine" else original(name)
    )
    engine = engine_module.RustEngine(EngineConfig())
    try:
        if missing:
            with pytest.raises(FileSystemError, match="capabilities"):
                await engine.start()
            assert engine.native is engine.pool is None
        else:
            await engine.start()
            assert engine.native is not None
    finally:
        await engine.close()
