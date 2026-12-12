import asyncio

import pytest

from reme.components.file_system import CallScope
from reme.schema.shell import ShellRequest


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tail",
    [
        "curl example.com",
        "echo $(whoami)",
        "echo `whoami`",
        "echo x &",
        "cat <(echo x)",
        "echo hi 2> remefs://digest/error",
        "sed -i 's/a/b/' remefs://digest/a",
        "awk 'BEGIN {system(\"bad\")}'",
        "jq '$ENV'",
        "break",
        "for p in a; do echo x;",
        "echo $HOME",
        "echo done &&",
        "for p in a; do echo hi && done",
        "echo 'unterminated",
        "xargs curl",
        "printf '%n' a",
    ],
)
async def test_preflight_rejects_bad_later_commands_before_any_mutation(filesystem, scope, tail):
    result = await filesystem.shell(ShellRequest(cmd="mkdir remefs://digest/should-not-exist; " + tail), scope=scope)
    assert result.exit_code == 2
    assert not (filesystem.workspace_path / "digest/should-not-exist").exists()


@pytest.mark.asyncio
async def test_loops_quotes_globs_and_control_have_invocation_local_state(filesystem, scope):
    (filesystem.workspace_path / "digest/a b.md").write_text("first\n", newline="\n")
    (filesystem.workspace_path / "digest/c.md").write_text("second\n", newline="\n")
    result = await filesystem.shell(
        ShellRequest(cmd='for p in remefs://digest/*.md; do cat -- "$p"; break; done'), scope=scope
    )
    assert result.exit_code == 0 and result.stdout == "first\n"
    result = await filesystem.shell(
        ShellRequest(cmd='for p in one two; do for q in x y; do echo "$p:$q"; continue; done; done'), scope=scope
    )
    assert result.stdout == "one:x\none:y\ntwo:x\ntwo:y\n"
    result = await filesystem.shell(ShellRequest(cmd="echo $p"), scope=scope)
    assert result.exit_code == 2
    result = await filesystem.shell(ShellRequest(cmd="for p in; do echo bad; done; echo good"), scope=scope)
    assert result.stdout == "good\n"


@pytest.mark.asyncio
async def test_early_close_does_not_publish_tee_or_error_redirects(filesystem, scope):
    cmd = "seq 10000 | tee remefs://digest/partial | head -n 1"
    result = await filesystem.shell(ShellRequest(cmd=cmd), scope=scope)
    assert result.exit_code == 0 and result.stdout == "1\n"
    assert not (filesystem.workspace_path / "digest/partial").exists()
    result = await filesystem.shell(
        ShellRequest(cmd="cat remefs://digest/missing | head -n 1 > remefs://digest/error"),
        scope=scope,
    )
    assert result.exit_code == 2
    assert not (filesystem.workspace_path / "digest/error").exists()
    assert filesystem.engine.native.active_streams == 0


@pytest.mark.asyncio
async def test_command_permission_and_loop_budget_are_shared(filesystem, scope):
    restricted = CallScope.from_config(read_paths=["remefs://digest"], commands=[])
    result = await filesystem.shell(ShellRequest(cmd="echo secret"), scope=restricted)
    assert result.exit_code == 2 and result.error["code"] == "permission_denied"
    filesystem.limits.max_commands = 2
    result = await filesystem.shell(ShellRequest(cmd="for p in a b c; do echo $p; done"), scope=scope)
    assert result.exit_code == 2 and result.error["code"] == "limit_exceeded"


@pytest.mark.asyncio
async def test_deadline_and_external_cancel_release_native_resources(filesystem, scope):
    filesystem.limits.max_vm_steps = 1000000000
    request = ShellRequest(cmd="awk 'BEGIN {while(1) x++}'", execution_timeout=0.005)
    result = await filesystem.shell(request, scope=scope)
    assert result.exit_code == 124 and result.timed_out
    task = asyncio.create_task(filesystem.shell(request.model_copy(update={"execution_timeout": 5}), scope=scope))
    await asyncio.sleep(0.005)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert filesystem.engine.native.active_streams == filesystem.engine.native.allocated_bytes == 0
