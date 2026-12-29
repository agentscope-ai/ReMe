"""Compare a full search with the first five hits in each worker's own order."""

from time import perf_counter_ns
from unittest.mock import patch

from reme.plugins.file_system import CallScope, FileSystem
from reme.plugins.file_system.schema import ShellRequest

from ..common import latency, rounds
from .cases import Case
from .runners import runners
from .suite import load, validate


def notes(count):
    files = {}
    for i in range(count):
        lines = f"TODO {i}\n"
        if i % 20 == 0:
            lines += "REVIEW item\n"
        if i == 0:
            lines += "BLOCKED release\n"
        files[f"{i:04}.md"] = lines.ljust(1023, ".") + "\n"
    return files


async def read_counts(storage, cases):
    """Repeat outside the measured workers to count logical Storage calls."""
    scope = CallScope(read_paths=["remefs://project"])
    counts = {}
    fs = FileSystem(refs={"storage": storage})
    fs.app = storage.app
    async with fs:
        for case in cases:
            request = ShellRequest(cmd=case.script.replace("@", "remefs://project"))
            batch_reads = 0
            read_group = storage.read_small_files

            async def counted(*args, **kwargs):
                nonlocal batch_reads
                results = await read_group(*args, **kwargs)
                batch_reads += len(results)
                return results

            with (
                patch.object(storage, "read_bytes", wraps=storage.read_bytes) as calls,
                patch.object(storage, "read_small_files", counted),
            ):
                result = await fs.shell(request, scope=scope)
            if (
                result.exit_code
                or result.stderr
                or result.stdout != case.stdout
                or result.truncated
                or result.timed_out
            ):
                raise ValueError(f"Instrumented search disagrees with {case.name}")
            counts[case.name] = calls.call_count + batch_reads
    return counts


async def compare(runner, files, label, repeats):
    # Bash's ripgrep normally walks files in parallel. Fix its order for this paired experiment only.
    rg = "rg -j 1" if runner.name == "bash" else "rg"
    script = f"{rg} -n '^{label} ' @"
    hits = [
        f"project/{name}:{line}:{text}\n"
        for name, body in files.items()
        for line, text in enumerate(body.splitlines(), 1)
        if text.startswith(label + " ")
    ]
    reference = Case("full", script, "".join(hits), paths=True)
    output = await runner.run(reference)
    if problem := validate(reference, output):
        raise ValueError(problem)
    full = output.stdout.decode()
    cases = [Case("full", script, full), Case("head", script + " | head -n 5", "".join(full.splitlines(True)[:5]))]
    samples = {case.name: [] for case in cases}
    for trial, case in rounds(cases, repeats):
        start = perf_counter_ns()
        output = await runner.run(case)
        elapsed = (perf_counter_ns() - start) / 1e6
        if problem := validate(case, output):
            raise ValueError(f"{runner.name} {label} {case.name}: {problem}")
        if trial:
            samples[case.name].append(elapsed)

    row = dict(runner=runner.name, files=len(files), pattern=label, matches=len(hits))
    for case in cases:
        row[case.name] = dict(stdout_bytes=len(case.stdout.encode()), **latency(samples[case.name]))
    if runner.name != "bash":
        for name, count in (await read_counts(runner.storage, cases)).items():
            row[name]["read_calls"] = count
    return row


async def run(args):
    files = notes(args.files)
    async with runners("warm") as group:
        await load(group, files)
        return [
            await compare(runner, files, label, args.repeats)
            for label in ("TODO", "REVIEW", "BLOCKED")
            for runner in group
        ]
