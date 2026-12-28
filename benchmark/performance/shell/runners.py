"""One driver for persistent Shell workers and fresh CLI processes."""

import asyncio
import os
import socket
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from reme import ReMe
from reme.plugins.file_system.components.storage import LocalStorage, SQLiteStorage
from reme.plugins.file_system.schema import WriteCondition

from ..fixtures import ROOT
from . import NAMES

BASH = ["bash", "--noprofile", "--norc"]
REME = [sys.executable, "-m", "reme.__main__"]


@dataclass(frozen=True)
class Output:
    code: int
    stdout: bytes
    stderr: bytes
    changed: tuple[str, ...] | None = None


@asynccontextmanager
async def process(argv, options, *, server=False):
    pipe = asyncio.subprocess.PIPE
    proc = await asyncio.create_subprocess_exec(
        *argv,
        **options,
        stdin=pipe,
        stdout=asyncio.subprocess.DEVNULL if server else pipe,
        stderr=None if server else pipe,
        limit=2**18,
    )
    try:
        yield proc
    finally:
        proc.stdin.close()
        if server and proc.returncode is None:
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=15)
        except TimeoutError:
            proc.kill()
            await proc.wait()


async def persistent(proc, script, bash):
    # Fixed single-line text fixtures contain no NUL. Drain the two pipes concurrently.
    if bash:
        script += r""" ; printf '\0%d\0' "$?"; printf '\0' >&2"""
    proc.stdin.write(script.encode() + b"\n")
    await proc.stdin.drain()
    try:
        stdout, stderr = await asyncio.gather(proc.stdout.readuntil(b"\0"), proc.stderr.readuntil(b"\0"))
        status = await proc.stdout.readuntil(b"\0")
    except asyncio.IncompleteReadError as exc:
        raise RuntimeError(f"Shell worker exited unexpectedly: {exc.partial.decode(errors='replace')}") from exc
    code, _, paths = status[:-1].partition(b" ")
    changed = None if bash else tuple(filter(None, paths.decode().split(",")))
    return Output(int(code), stdout[:-1], stderr[:-1], changed)


async def invoke(argv, options):
    proc = await asyncio.create_subprocess_exec(
        *argv,
        **options,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await proc.communicate()
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    return Output(proc.returncode, stdout, stderr)


async def service(stack, name, options):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    argv = REME + [
        "start",
        "config=file_system",
        "workspace.root=.",
        "service.host=127.0.0.1",
        f"service.port={port}",
        "service.mcp.enabled=false",
        "jobs.file-system.refresh_indexes.enabled=false",
        "jobs.file-system.reconcile_indexes.enabled=false",
    ]
    if name == "sqlite":
        argv += [
            "components.storage.sqlite_default.backend=sqlite",
            "components.file_system.file-system.default.refs.storage=sqlite_default",
        ]
    proc = await stack.enter_async_context(process(argv, options, server=True))
    async with asyncio.timeout(90):
        while proc.returncode is None:
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", port)
            except OSError:
                await asyncio.sleep(0.1)
            else:
                writer.close()
                await writer.wait_closed()
                return REME + ["shell", "--url", f"http://127.0.0.1:{port}"]
    raise RuntimeError(f"{name} HTTP service exited with {proc.returncode}")


@dataclass
class Runner:
    name: str
    storage: LocalStorage | SQLiteStorage
    options: dict
    worker: asyncio.subprocess.Process | None = None
    cli: list[str] | None = None

    async def run(self, case):
        bash = self.name == "bash"
        script = case.script.replace("@", "project" if bash else "remefs://project")
        async with asyncio.timeout(45):
            if self.worker:
                return await persistent(self.worker, script, bash)
            return await invoke(self.cli + [script if bash else f"cmd={script}"], self.options)

    async def load(self, notes):
        for entry in [item async for item in self.storage.iterdir(ROOT)]:
            await self.storage.unlink(entry.path, expected_token=entry.change_token)
        for name, text in notes.items():
            await self.storage.write_bytes(ROOT.child(name), text.encode(), condition=WriteCondition("missing"))

    async def snapshot(self):
        contents = {}
        async for entry in self.storage.iterdir(ROOT):
            contents[entry.path.parts[-1]] = b"".join([chunk async for chunk in self.storage.read_bytes(entry.path)])
        return contents


@asynccontextmanager
async def runners(mode):
    """Keep independent volumes on one filesystem, outside the checkout."""
    with TemporaryDirectory() as base:
        async with AsyncExitStack() as stack:
            group = []
            for name in NAMES:
                workspace = Path(base) / name
                context = ReMe(plugins=[], workspace={"root": str(workspace)})
                backend = SQLiteStorage if name == "sqlite" else LocalStorage
                storage = backend()
                storage.app = context
                await stack.enter_async_context(storage)
                await storage.mkdir(ROOT)
                env = {
                    "HOME": str(workspace),
                    "REME_TOKEN": os.urandom(24).hex(),
                    "PATH": os.environ["PATH"],
                    "LC_ALL": "C",
                    "PYTHONUTF8": "1",
                    "PYTHONPATH": os.pathsep.join(
                        [str(Path(__file__).resolve().parents[3]), os.environ.get("PYTHONPATH", "")]
                    ),
                }
                options = {"env": env, "cwd": workspace}
                runner = Runner(name, storage, options)
                if mode == "warm":
                    worker = Path(__file__).resolve().with_name("worker.py")
                    argv = BASH if name == "bash" else [sys.executable, str(worker), name]
                    runner.worker = await stack.enter_async_context(process(argv, options))
                else:
                    runner.cli = BASH + ["-c"] if name == "bash" else await service(stack, name, options)
                group.append(runner)
            yield group
