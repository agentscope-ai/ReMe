"""Validate every answer before publishing latency for that task."""

import hashlib
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from itertools import combinations
from time import perf_counter_ns

from ..common import environment, rounds
from . import NAMES
from .cases import CHECKS, NOTES, workloads
from .runners import runners


def fingerprint(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def stdout(case, data):
    if case.paths:
        return sorted(line.removeprefix(b"remefs://") for line in data.splitlines(keepends=True))
    return data


def validate(case, output):
    if output.code != case.code or output.stderr:
        return f"exit {output.code}, expected {case.code}, stderr={output.stderr[:240]!r}"
    if output.changed is not None and output.changed != tuple(sorted("project/" + p for p in case.changes)):
        return f"unexpected changed_paths: {output.changed}"
    if stdout(case, output.stdout) != stdout(case, case.stdout.encode()):
        return f"stdout mismatch: {output.stdout[:120]!r} vs {case.stdout.encode()[:120]!r}"
    return None


def after(notes, case):
    return {path: text for path, text in (notes | case.changes).items() if text is not None}


async def load(group, notes):
    for runner in group:
        await runner.load(notes)
        if await runner.snapshot() != {path: text.encode() for path, text in notes.items()}:
            raise ValueError(f"{runner.name}: invalid fixture")


async def check(group):
    await load(group, NOTES)
    notes = NOTES
    records = []
    for category, cases in CHECKS.items():
        for case in cases:
            notes = after(notes, case)
            expected = {path: text.encode() for path, text in notes.items()}
            errors = {}
            outputs = {}
            for runner in group:
                result = await runner.run(case)
                files = await runner.snapshot()
                outputs[runner.name] = (result.code, stdout(case, result.stdout), result.stderr, files)
                if problem := validate(case, result):
                    errors[runner.name] = problem
                elif files != expected:
                    errors[runner.name] = "workspace mismatch"
                if files != expected and runner.name != "bash":
                    # Keep the failed snapshot above, but start the next step from its specified inputs.
                    await runner.load(notes)
            if "bash" in errors:
                raise ValueError(f"Invalid Bash reference for {case.name}: {errors['bash']}")
            equal = {
                f"{a}/{b}": a not in errors and b not in errors and outputs[a] == outputs[b]
                for a, b in combinations(NAMES, 2)
            }
            records.append(dict(category=category, case=case.name, equal=equal, errors=errors))
    return records


async def measure(group, case, notes, repeats):
    expected = {path: text.encode() for path, text in after(notes, case).items()}
    samples = {runner.name: [] for runner in group}
    errors = {}
    for trial, runner in rounds(group, repeats):
        if runner.name in errors:
            continue
        if case.changes:
            await runner.load(notes)
        start = perf_counter_ns()
        output = await runner.run(case)
        elapsed = (perf_counter_ns() - start) / 1e6
        problem = validate(case, output)
        if not problem and (case.changes or trial in (0, repeats)) and await runner.snapshot() != expected:
            problem = "workspace mismatch"
        if problem:
            errors[runner.name] = f"trial {trial}: {problem}"
        elif trial:
            samples[runner.name].append(round(elapsed, 4))
    return dict(case=case.name, script=case.script, expected_exit=case.code, errors=errors, samples_ms=samples)


def system_info():
    def run(*args):
        return subprocess.check_output(args, text=True).splitlines()[0]

    result = dict(
        environment(),
        kernel=platform.release(),
        sqlite=sqlite3.sqlite_version,
        bash=run("bash", "--version"),
        rg=run("rg", "--version"),
    )
    if sys.platform == "linux":
        result.update(
            os=platform.freedesktop_os_release()["PRETTY_NAME"],
            cpus=len(os.sched_getaffinity(0)),
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            libc=" ".join(platform.libc_ver()),
            filesystem=(
                run("findmnt", "-n", "-o", "FSTYPE", "--target", tempfile.gettempdir())
                if shutil.which("findmnt")
                else run("stat", "-f", "-c", "%T", tempfile.gettempdir())
            ),
            coreutils=run("cat", "--version"),
            sed=run("sed", "--version"),
            grep=run("grep", "--version"),
        )
    return result


async def run(args):
    report = dict(
        environment=system_info(), repeats=0 if args.check_only else args.repeats, notes_sha256=fingerprint(NOTES)
    )
    for mode in (["warm", "cli"] if args.mode == "both" else [args.mode]):
        async with runners(mode) as group:
            checks = await check(group)
            report[mode] = dict(checks=checks, tasks=[])
            if args.check_only:
                continue
            report[mode]["tasks"] = await measure_tasks(group, workloads(args.sizes), args.repeats, mode)
    return report


async def measure_tasks(group, fixtures, repeats, mode):
    tasks = []
    for notes, cases in fixtures:
        await load(group, notes)
        digest = fingerprint(notes)
        for case in cases:
            print(mode, case.name, file=sys.stderr, flush=True)
            row = await measure(group, case, notes, repeats)
            tasks.append(dict(row, files_sha256=digest))
    return tasks
