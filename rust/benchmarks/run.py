"""Measure release-wheel APIs and local CLI tools on identical in-memory inputs."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import reme_engine


def prepare(root):
    records = 20000
    text = b"".join(
        f"{'error' if i % 10 == 0 else 'info'} item{i:05d} {i % 1000} payload00000000\n".encode()
        for i in range(records)
    )
    csv = b"".join(f"item{i:05d},{i % 1000},payload00000000\n".encode() for i in range(records))
    ndjson = b"".join(
        (json.dumps({"n": i % 1000, "name": f"item{i:05d}", "ok": i % 2 == 0}, separators=(",", ":")) + "\n").encode()
        for i in range(records)
    )
    numbers = b"".join(f"{i * 137 % 10000}\n".encode() for i in range(records))
    repeated = b"".join(f"item{i // 10:05d}\n".encode() for i in range(records))
    data = {
        "text": text,
        "csv": csv,
        "json": ndjson,
        "numbers": numbers,
        "repeated": repeated,
        "tiny": b"info item00000 7 payload00000000\n" * 32,
    }
    for name, content in data.items():
        (root / f"{name}.data").write_bytes(content)
    cases = []

    def add(name, operation, config, dataset, command, canonical="bytes"):
        command[0] = shutil.which(command[0]) or command[0]
        cases.append(
            {
                "name": name,
                "operation": operation,
                "configuration": config,
                "input": str(root / f"{dataset}.data"),
                "command": command,
                "canonical": canonical,
            }
        )

    add("wc", "wc", {}, "text", ["wc"], "counts")
    add("cut", "cut", {"delimiter": ",", "ranges": [[2, 2]]}, "csv", ["cut", "-d,", "-f2"])
    add("sort_numeric", "sort", {"numeric": True}, "numbers", ["sort", "-n"])
    add("uniq", "uniq", {}, "repeated", ["uniq"])
    add(
        "grep_count",
        "search",
        {"pattern": "error", "fixed": True, "count_only": True},
        "text",
        ["grep", "-Fc", "error"],
        "search_count",
    )
    add("grep_lines", "search", {"pattern": "info", "fixed": True}, "text", ["grep", "-F", "info"], "search_lines")
    add("sed_identity", "sed", {"scripts": []}, "text", ["sed", "-e", ""])
    add("sed_replace", "sed", {"scripts": ["s/payload/value/g"]}, "text", ["sed", "s/payload/value/g"])
    add("awk_count", "awk", {"program": "END {print NR}"}, "text", ["awk", "END {print NR}"])
    add("awk_sum", "awk", {"program": "{s += $3} END {print s}"}, "text", ["awk", "{s += $3} END {print s}"])
    add("awk_field", "awk", {"program": "{print $2}"}, "text", ["awk", "{print $2}"])
    add("awk_filter", "awk", {"program": "$3 > 500 {print $2}"}, "text", ["awk", "$3 > 500 {print $2}"])
    add("jq_identity", "jq", {"program": ".", "compact": True}, "json", ["jq", "-cS", "."])
    add("jq_field", "jq", {"program": ".n", "compact": True}, "json", ["jq", "-c", ".n"])
    add(
        "jq_filter",
        "jq",
        {"program": "select(.ok) | .name", "raw_output": True},
        "json",
        ["jq", "-r", "select(.ok) | .name"],
    )
    for name, operation, config, command in [
        ("tiny_awk", "awk", {"program": "{s += $3} END {print s}"}, ["awk", "{s += $3} END {print s}"]),
        ("tiny_sed", "sed", {"scripts": ["s/payload/value/g"]}, ["sed", "s/payload/value/g"]),
    ]:
        add(name, operation, config, "tiny", command)
    (root / "cases.json").write_text(json.dumps(cases, indent=2))
    return cases


def native(engine, case, data, chunk):
    output = bytearray()
    events = []
    calls = 1
    started = time.perf_counter_ns()
    with engine.open(case["operation"], case["configuration"], {"max_vm_steps": 100000000}) as stream:
        batch = stream.drain()
        offset = 0
        finishing = False
        while True:
            output.extend(batch.output)
            events.extend(batch.events)
            if batch.busy:
                calls += 1
                batch = stream.drain()
            elif finishing:
                status = batch.status
                break
            elif offset < len(data) and not batch.done:
                calls += 1
                batch = stream.feed(data[offset : offset + chunk])
                if batch.consumed == 0 and not batch.busy and not batch.done:
                    raise RuntimeError(f"{case['name']}: stream made no progress")
                offset += batch.consumed
            else:
                calls += 1
                finishing = True
                batch = stream.finish()
    elapsed = time.perf_counter_ns() - started
    if case["canonical"] == "counts":
        event = events[-1]
        output = f"{event.lines} {event.words} {event.bytes}\n".encode()
    elif case["canonical"] == "search_count":
        output = f"{events[-1].selected_lines}\n".encode()
    elif case["canonical"] == "search_lines":
        output = b"".join(
            event.text.encode() + b"\n" for event in events if isinstance(event, reme_engine.RemeMatchEvent)
        )
    assert engine.allocated_bytes == engine.active_streams == 0
    return bytes(output), status, calls, elapsed


def system(case, data):
    started = time.perf_counter_ns()
    result = subprocess.run(
        case["command"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "LC_ALL": "C"},
        timeout=30,
    )
    elapsed = time.perf_counter_ns() - started
    assert result.returncode in (0, 1), (case["name"], result.stderr)
    output = result.stdout
    if case["canonical"] == "counts":
        output = (" ".join(output.decode().split()) + "\n").encode()
    return output, result.returncode, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="Generate inputs and CLI references only")
    parser.add_argument("--output-dir", type=Path, help="Artifact directory; defaults to a new temporary directory")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--chunks", default="65536")
    parser.add_argument("--filter", default="")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    chunks = [int(value) for value in args.chunks.split(",")]
    if not chunks or any(chunk < 1 or chunk > 65536 for chunk in chunks):
        parser.error("--chunks must contain sizes from 1 to 65536")
    root = args.output_dir or Path(tempfile.mkdtemp(prefix="reme-engine-benchmark-"))
    root.mkdir(parents=True, exist_ok=True)
    print(f"Artifacts: {root.resolve()}", file=sys.stderr)
    cases = [case for case in prepare(root.resolve()) if args.filter in case["name"]]
    if not cases:
        parser.error("--filter selected no cases")
    for case in cases:
        expected, code, _ = system(case, Path(case["input"]).read_bytes())
        reference = root.resolve() / f"{case['name']}.expected"
        reference.write_bytes(expected)
        case.update(expected=str(reference), status=code)
    (root / "cases.json").write_text(json.dumps(cases, indent=2))
    if args.prepare:
        return
    rows = []
    gc.disable()
    with reme_engine.RemeEngine() as engine:
        for case in cases:
            data = Path(case["input"]).read_bytes()
            expected, code, _ = system(case, data)
            for chunk in chunks:
                first, status, _, _ = native(engine, case, data, chunk)
                assert first == expected and status == code, case["name"]
                native_times = []
                cli_times = []
                for _ in range(args.repetitions):
                    output, status, calls, ns = native(engine, case, data, chunk)
                    native_times.append(ns)
                    cli_output, cli_status, ns = system(case, data)
                    cli_times.append(ns)
                    assert output == cli_output and status == cli_status
                row = {
                    "name": case["name"],
                    "input_bytes": len(data),
                    "output_bytes": len(expected),
                    "native_ms": statistics.median(native_times) / 1e6,
                    "cli_ms": statistics.median(cli_times) / 1e6,
                    "native_times_ns": native_times,
                    "cli_times_ns": cli_times,
                    "chunk": chunk,
                    "calls": calls,
                    "sha256": hashlib.sha256(expected).hexdigest(),
                    "status": code,
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
    result = {
        "platform": platform.platform(),
        "python": sys.version,
        "engine": reme_engine.__version__,
        "commands": {case["name"]: case["command"] for case in cases},
        "notes": (
            "Memory inputs; release wheel; CLI includes startup and pipes; "
            "parser VM budget raised to 100M; default other limits."
        ),
        "rows": rows,
    }
    (root / f"results-{args.filter or 'all'}-{args.chunks.replace(',', '_')}.json").write_text(
        json.dumps(result, indent=2)
    )


if __name__ == "__main__":
    main()
