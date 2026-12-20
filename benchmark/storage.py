"""Measure traversal and one-byte append costs separately from instrumentation."""

import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from reme.schema.shell import ShellRequest
from reme.schema.storage import WriteCondition

from .common import latency
from .fixtures import BACKENDS, ROOT, project


async def measure(backend, workspace, count, sizes, repeats):
    async with project(backend, workspace) as (fs, scope):
        storage = fs.storage
        for i in range(count):
            await storage.write_bytes(ROOT.child(f"{i:04}.md"), b"", condition=WriteCondition("missing"))

        async def walk():
            entries = 0
            async with fs.files(scope=scope) as files:
                async for _ in files.walk("remefs://project"):
                    entries += 1
            if entries != count + 1:
                raise ValueError(f"Expected {count + 1} entries, got {entries}")
            return entries

        with patch.object(storage, "stat", wraps=storage.stat) as stat:
            traversal = {"entries": await walk(), "backend_stat_calls": stat.await_count}
        times = []
        for _ in range(repeats):
            start = perf_counter()
            await walk()
            times.append((perf_counter() - start) * 1000)
        traversal.update(latency(times))

        appends = []
        path = ROOT.child("payload.bin")
        request = ShellRequest(cmd="printf x >> remefs://project/payload.bin")
        for size in sizes:
            payload = b"a" * size

            async def append(*, trace=False):
                await storage.write_bytes(path, payload, condition=WriteCondition())
                if trace:
                    tracemalloc.start()
                try:
                    start = perf_counter()
                    result = await fs.shell(request, scope=scope)
                    elapsed = (perf_counter() - start) * 1000
                    peak = tracemalloc.get_traced_memory()[1] if trace else None
                finally:
                    if trace:
                        tracemalloc.stop()
                if (
                    result.exit_code
                    or result.stderr
                    or result.stdout
                    or result.error
                    or result.timed_out
                    or result.truncated
                ):
                    raise ValueError(f"Append failed for {size} bytes: {result.stderr}")
                if b"".join([chunk async for chunk in storage.read_bytes(path)]) != payload + b"x":
                    raise ValueError("Append changed file contents")
                return elapsed, peak

            await append()
            _, peak = await append(trace=True)
            times = [(await append())[0] for _ in range(repeats)]
            appends.append({"source_bytes": size, "python_peak_bytes": peak, **latency(times)})
        return {"storage": backend.__name__, "walk": traversal, "append": appends}


async def run(args):
    with TemporaryDirectory() as workspace:
        return [
            await measure(
                backend, Path(workspace) / backend.__name__, args.files, [size << 20 for size in args.mib], args.repeats
            )
            for backend in BACKENDS
        ]
