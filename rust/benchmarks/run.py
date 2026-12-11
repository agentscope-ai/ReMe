"""Compare the release wheel and local CLI tools on the same workloads."""

import argparse
import base64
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
        "left": b"".join(f"row{i:04d}\n".encode() for i in range(2000)),
        "right": b"".join(f"row{i:04d}\n".encode() for i in range(2000) if i != 999),
        "base64": base64.encodebytes(text),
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
        paths = [str(root / f"{name}.data") for name in ((dataset,) if isinstance(dataset, str) else dataset)]
        # On macOS compare the shipped commands even when Homebrew shadows them.
        search_path = os.defpath if sys.platform == "darwin" else None
        command[0] = shutil.which(command[0], path=search_path) or command[0]
        if len(paths) > 1:
            command.extend(paths)
        cases.append(
            {
                "name": name,
                "operation": operation,
                "configuration": config,
                "inputs": paths,
                "command": command,
                "canonical": canonical,
            }
        )

    add("line_select", "line_select", {"start": 1000, "end": 1500}, "text", ["sed", "-n", "1000,1500p;1500q"])
    add("head", "head", {"count": 100}, "text", ["head", "-n", "100"])
    add("tail", "tail", {"count": 100}, "text", ["tail", "-n", "100"])
    add("tr", "tr", {"set1": "a-z", "set2": "A-Z"}, "text", ["tr", "a-z", "A-Z"])
    add("nl", "nl", {}, "text", ["nl"])
    add("digest", "digest", {"algorithm": "sha256"}, "text", ["openssl", "dgst", "-sha256", "-r"], "digest")
    add("base64_decode", "base64", {"decode": True}, "base64", ["base64", "-d"])
    add("hex", "hex", {"plain": True}, "text", ["xxd", "-p", "-c", "16"])
    add(
        "format",
        "format",
        {"format": "%04d %s\n", "arguments": [7, "items"]},
        (),
        ["printf", "%04d %s\n", "7", "items"],
    )
    add("sequence", "sequence", {"end": 5000}, (), ["seq", "1", "5000"])
    for op, cmd in [("diff", ["diff", "-u", "-L", "left", "-L", "right"]), ("paste", ["paste"]), ("comm", ["comm"])]:
        add(op, op, {}, ("left", "right"), cmd)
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
    assert {case["operation"] for case in cases} == set(reme_engine.engine_info().supported_operations)
    return cases


def native(engine, case, data, chunk):
    output = bytearray()
    events = []
    calls = 1
    started = time.perf_counter_ns()
    with engine.open(case["operation"], case["configuration"], {"max_vm_steps": 100000000}) as stream:
        batch = stream.drain()
        offsets = [0] * len(data)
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
            elif len(data) > 1 and (i := stream.wants()) is not None:
                calls += 2  # wants and feed_inputs/end_input
                if offsets[i] == len(data[i]):
                    batch = stream.end_input(i)
                else:
                    windows = tuple(source[pos : pos + chunk] for source, pos in zip(data, offsets))
                    consumed, batch = stream.feed_inputs(windows)
                    if batch.consumed == 0:
                        raise RuntimeError(f"{case['name']}: input {i} stalled")
                    offsets = [pos + n for pos, n in zip(offsets, consumed)]
            elif len(data) == 1 and offsets[0] < len(data[0]) and not batch.done:
                offset = offsets[0]
                calls += 1
                batch = stream.feed(data[0][offset : offset + chunk])
                if batch.consumed == 0 and not batch.busy and not batch.done:
                    raise RuntimeError(f"{case['name']}: stream made no progress")
                offsets[0] += batch.consumed
            else:
                calls += 1 + (len(data) > 1)
                finishing = True
                batch = stream.finish()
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
    output = bytes(output)
    return output, status, calls, time.perf_counter_ns() - started


def system(case, data):
    started = time.perf_counter_ns()
    result = subprocess.run(
        case["command"],
        input=data[0] if len(data) == 1 else b"",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "LC_ALL": "C"},
        timeout=30,
    )
    # The two diff fixtures differ. All other commands, including grep, should succeed.
    expected_status = 1 if case["operation"] == "diff" else 0
    if result.returncode != expected_status:
        raise RuntimeError(f"{case['name']}: exit {result.returncode}, expected {expected_status}: {result.stderr!r}")
    output = result.stdout
    if case["canonical"] == "counts":
        output = (" ".join(output.decode().split()) + "\n").encode()
    elif case["canonical"] == "digest":
        output = output.split()[0]
    return output, result.returncode, time.perf_counter_ns() - started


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
        expected, code, _ = system(case, [Path(path).read_bytes() for path in case["inputs"]])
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
            data = [Path(path).read_bytes() for path in case["inputs"]]
            expected = Path(case["expected"]).read_bytes()
            code = case["status"]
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
                    "input_bytes": sum(map(len, data)),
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
            "Native inputs are preloaded; CLI includes startup, pipes and multi-input file reads; "
            "parser VM budget raised to 100M; default other limits."
        ),
        "rows": rows,
    }
    (root / f"results-{args.filter or 'all'}-{args.chunks.replace(',', '_')}.json").write_text(
        json.dumps(result, indent=2)
    )


if __name__ == "__main__":
    main()
