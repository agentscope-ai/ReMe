"""Measure shared FileSystem searches and event-loop delay separately from Shell timings."""

import asyncio
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from reme.plugins.file_system.components.storage import LocalStorage, SQLiteStorage
from reme.schema.shell import ShellRequest
from reme.schema.storage import WriteCondition

from ..common import latency
from ..fixtures import ROOT, project
from .cases import workloads
from .runners import Output
from .suite import validate


async def measure(search, concurrency, repeats):
    samples, delays = [], []
    done = False

    async def observe():
        while not done:
            start = perf_counter()
            await asyncio.sleep(0.005)
            delays.append(round(1000 * (perf_counter() - start) - 5, 3))

    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(observe())
        try:
            for _ in range(repeats):
                requests = [tasks.create_task(search()) for _ in range(concurrency)]
                samples.extend(await asyncio.gather(*requests))
        finally:
            done = True
    result = dict(concurrency=concurrency, samples_ms=samples, loop_lag=latency(delays))
    if sys.platform == "linux":
        import resource

        result["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result


async def run(args):
    backend = {"local": LocalStorage, "sqlite": SQLiteStorage}[args.backend]
    files, case = next(
        (files, case) for files, cases in workloads([args.files]) for case in cases if case.name == f"rg-{args.files}"
    )
    request = ShellRequest(cmd=case.script.replace("@", "remefs://project"))
    counts = Counter()

    def track(function, key):
        async def counted(*values):
            counts[key] += 1
            return await function(*values)

        return counted

    with TemporaryDirectory() as workspace:
        async with project(backend, Path(workspace)) as (fs, scope):
            fs.limits = fs.limits.model_copy(update={"max_concurrent_calls": 8})
            for name, body in files.items():
                await fs.storage.write_bytes(ROOT.child(name), body.encode(), condition=WriteCondition())

            async def search():
                start = perf_counter()
                result = await fs.shell(request, scope=scope)
                elapsed = round((perf_counter() - start) * 1000, 3)
                output = Output(result.exit_code, result.stdout.encode(), result.stderr.encode())
                if result.error or result.timed_out or result.truncated or validate(case, output):
                    raise ValueError(f"{backend.__name__} failed {case.name}")
                return elapsed

            with (
                patch.object(fs.storage, "_io", track(fs.storage._io, "storage")),
                patch.object(fs.engine, "step", track(fs.engine.step, "engine")),
            ):
                await search()
            groups = [await measure(search, size, args.repeats) for size in (1, 4, 8)]
            return dict(case=case.name, backend=backend.__name__, submissions=counts, scaling=groups)
