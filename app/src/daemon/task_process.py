"""Start a task with the same environment and protocol from the CLI or daemon."""

import asyncio
import json
import os
import signal
import sys

from ..schema.common import FlowError, uid
from ..task.catalog import TaskCatalog
from .channel import LIMIT, encode


async def spawn(config, task, environment, stderr):
    if os.name != "posix":
        raise FlowError("unsupported_platform", "Task execution requires POSIX process groups")
    allowed = {
        "HOME",
        "PATH",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        *task.env,
    } - {config.service.token_env}
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        f"{__package__}.task_worker",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=stderr,
        start_new_session=True,
        env={k: v for k, v in environment.items() if k in allowed},
        limit=LIMIT,
    )


async def run_local(cls, plan, name, args, environment):
    """Run a direct task in a fresh child, without a listener, queue or service token."""
    plan.for_application(cls)
    catalog = TaskCatalog(plan.registry)
    tid = uid()
    raw = encode(catalog.prepare(plan, name, args, direct=True, task_id=tid))
    config = plan.config
    proc = await spawn(config, catalog.get(name), environment, None)
    assert proc.stdin
    assert proc.stdout
    try:
        async with asyncio.timeout(config.daemon.startup_timeout):
            proc.stdin.write(raw)
            await proc.stdin.drain()
            first = await proc.stdout.readline()
            hello = json.loads(first) if first else {}
            if hello.get("kind") != "ready":
                raise FlowError(hello.get("code", "launch_failed"))
            proc.stdin.write(b"go\n")
            await proc.stdin.drain()
        async for line in proc.stdout:
            message = json.loads(line)
            if message["kind"] == "progress":
                print(json.dumps(message["value"], ensure_ascii=False), file=sys.stderr)
                continue
            code = await proc.wait()
            if code == 0 and message["kind"] == "result":
                return {"task_id": tid, "name": name, "state": "succeeded", "result": message["value"]}
            raise FlowError(message.get("code", "task_failed"))
        raise FlowError("task_failed")
    except TimeoutError:
        raise FlowError("startup_timeout") from None
    finally:
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                await asyncio.wait_for(proc.wait(), timeout=5)
            except TimeoutError:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
