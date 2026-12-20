"""Measure Storage stat calls during traversal and Python peak memory during a one-byte append."""

import argparse
import asyncio
import json
import time
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from reme.components.file_system import CallScope, FileSystem
from reme.components.storage import LocalStorage, SQLiteStorage
from reme.core.context import ApplicationContext
from reme.schema.file_path import BackendPath
from reme.schema.shell import ShellRequest
from reme.schema.storage import WriteCondition


async def measure(backend, workspace, count, sizes):
    context = ApplicationContext(workspace_dir=str(workspace))
    root = BackendPath(("project",))
    scope = CallScope(read_paths=["remefs://project"], write_paths=["remefs://project"])
    async with backend(app_context=context) as storage, FileSystem(app_context=context, storage=storage) as fs:
        await storage.mkdir(root)
        for i in range(count):
            await storage.write_bytes(root.child(f"{i}.md"), b"", condition=WriteCondition("missing"))
        started = time.perf_counter()
        with patch.object(storage, "stat", wraps=storage.stat) as stat:
            async with fs.files(scope=scope) as files:
                entries = sum([1 async for _ in files.walk("remefs://project")])
            assert entries == count + 1
            walk = {
                "entries": entries,
                "backend_stat_calls": stat.await_count,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        appends = []
        path = root.child("payload.bin")
        for size in sizes:
            await storage.write_bytes(path, b"a" * size, condition=WriteCondition())
            tracemalloc.start()
            try:
                started = time.perf_counter()
                result = await fs.shell(ShellRequest(cmd="printf x >> remefs://project/payload.bin"), scope=scope)
                elapsed = time.perf_counter() - started
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert result.exit_code == 0 and (await storage.stat(path)).size == size + 1
            appends.append({"source_bytes": size, "python_peak_bytes": peak, "elapsed_ms": round(elapsed * 1000, 2)})
        return {"storage": backend.__name__, "walk": walk, "append": appends}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=int, default=1000)
    parser.add_argument("--mib", type=int, nargs="+", default=[1, 4])
    args = parser.parse_args()
    if args.files < 1 or min(args.mib) < 1:
        parser.error("file counts and sizes must be positive")
    with TemporaryDirectory() as workspace:
        for backend in (LocalStorage, SQLiteStorage):
            print(
                json.dumps(
                    await measure(
                        backend, Path(workspace) / backend.__name__, args.files, [size << 20 for size in args.mib]
                    )
                )
            )


if __name__ == "__main__":
    asyncio.run(main())
