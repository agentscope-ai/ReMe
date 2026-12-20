"""Small fixtures exercise the benchmark contract without speed thresholds."""

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark import search, storage
from benchmark.common import latency, rounds
from benchmark.fixtures import BACKENDS
from benchmark.report import render
from benchmark.shell import preview, scaling, small, suite
from benchmark.shell.cases import Case, workloads
from benchmark.shell.runners import Output, runners
from benchmark.shell.suite import measure, run, validate


def test_exact_output_and_search_order():
    case = Case("lines", "cat @/a", "a\nb\n")
    assert not validate(case, Output(0, b"a\nb\n", b""))
    for result in (
        Output(0, b"b\na\n", b""),
        Output(0, b"a\nb", b""),
        Output(0, b"a\nb\n", b"truncated"),
        Output(1, b"a\nb\n", b""),
        Output(0, b"a\nb\n", b"", ("project/a",)),
    ):
        assert validate(case, result)

    case = Case("paths", "rg x @", "project/a:1:x\nproject/b:1:x\n", paths=True)
    assert not validate(case, Output(0, b"remefs://project/b:1:x\nremefs://project/a:1:x\n", b""))
    assert validate(case, Output(0, b"project/a:1:x\nproject/a:1:x\n", b""))


def test_workload_sizes_and_limits():
    assert [name for trial, name in rounds("ABC", 3) if trial] == list("BCACABABC")
    assert latency(list(range(20, 0, -1))) == {"median_ms": 10.5, "p95_ms": 19}
    for files, cases in workloads([100, 1000]):
        assert all(len(data.encode()) in (1024, 32768, 1 << 20, 4 << 20) for data in files.values())
        assert all(len(case.stdout.encode()) + case.stdout.count("project/") * 9 <= 65536 for case in cases)


@pytest.mark.asyncio
@pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash") or not shutil.which("rg"), reason="needs Bash and rg"
)
async def test_three_shells(monkeypatch):
    result = await run(SimpleNamespace(mode="warm", repeats=1, check_only=True))
    for row in result["warm"]["checks"]:
        assert not row["errors"] and all(row["equal"].values()), row
    async with runners("warm") as group:
        files = preview.notes(8)
        for runner in group:
            await runner.load(files)
            row = await preview.compare(runner, files, "TODO", 1)
            assert row["head"]["stdout_bytes"] < row["full"]["stdout_bytes"]
            if runner.name != "bash":
                assert row["full"]["read_calls"] == 8
                assert row["head"]["read_calls"] == 5
        case = Case("append", "printf x >> @/log.md", changes={"log.md": "ax"})
        row = await measure(group, case, {"log.md": "a"}, 2)
        assert not row["errors"]
        assert all(len(samples) == 2 for samples in row["samples_ms"].values())

        # A wrong change list must fail even if the files match.
        # On older glibc a failed atomic move must not count against the following rm.
        local = next(runner for runner in group if runner.name == "local")
        execute = local.run

        async def faulty_write(case):
            if case.name == "move":
                return Output(2, b"", b"unsupported operation")
            result = await execute(case)
            return replace(result, changed=()) if case.name == "tee" else result

        monkeypatch.setattr(local, "run", faulty_write)
        monkeypatch.setattr(suite, "CHECKS", {"write": suite.CHECKS["write"]})
        *_, tee, moved, removed = await suite.check(group)
        assert "changed_paths" in tee["errors"]["local"] and not tee["equal"]["bash/local"]
        assert set(moved["errors"]) == {"local"} and not moved["equal"]["bash/local"]
        assert not removed["errors"] and all(removed["equal"].values())


@pytest.mark.parametrize(("data", "page"), [("linux.json", "README.md"), ("small.json", "small.md")])
def test_published_tables_match_samples(data, page):
    root = Path(__file__).resolve().parents[2]
    results = root / "benchmark/results"
    report = json.loads((results / data).read_text(encoding="utf-8"))
    assert render(report) in (results / page).read_text(encoding="utf-8")
    for language, name in [("en", "README.md"), ("zh", "README_ZH.md")]:
        homepage = (root / name).read_text(encoding="utf-8")
        for table in render(report, language).split("\n\n"):
            assert table in homepage


def test_small_files_match_published_workloads():
    path = Path(__file__).resolve().parents[2] / "benchmark/results/small.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = iter(report["small"])
    for files, cases in small.workloads():
        digest = suite.fingerprint(files)
        for case in cases:
            row = next(rows)
            assert (row["case"], row["script"], row["expected_exit"]) == (case.name, case.script, case.code)
            assert row["files_sha256"] == digest and not row["errors"]
            assert all(len(values) == report["repeats"] for values in row["samples_ms"].values())
            if case.name in {"cat-16KiB", "cat-4x4096", "cat-16x1024", "cat-64x256"}:
                assert len(case.stdout.encode()) == 16384
    assert next(rows, None) is None


def test_small_files_optional_baseline():
    row = dict(case="cat-1KiB", samples_ms=dict(bash=[1], local=[2], sqlite=[3]), errors={})
    report = dict(small=[row], repeats=1, reme_python_sha256={"current": "current"})
    assert "speedup" not in render(report)
    report["reme_python_sha256"]["baseline"] = "before"
    row["samples_ms"]["baseline"] = [5]
    assert "2.50×" in render(report)
    for locale in ("en", "zh"):
        homepage = render(report, locale)
        assert "| 1.00 | 2.00 | 3.00 |" in homepage
        assert "5.00" not in homepage and "2.50×" not in homepage
    row["errors"]["baseline"] = "truncated"
    text = render(report)
    assert "FAIL" in text and "truncated" in text and "×" not in text


def test_no_ratio_for_failed_sample():
    row = dict(case="cat-1KiB", samples_ms=dict(bash=[1], local=[3], sqlite=[]), errors={"sqlite": "truncated"})
    text = render({"warm": {"checks": [], "tasks": [row]}, "repeats": 1})
    assert "FAIL" in text and "truncated" in text and "×" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", BACKENDS)
async def test_storage_measurement(tmp_path, backend):
    row = await storage.measure(backend, tmp_path, 3, [256], 2)
    assert row["walk"]["entries"] == 4
    assert row["append"][0]["source_bytes"] == 256
    assert row["append"][0]["python_peak_bytes"] > 0


def test_search_measurements():
    assert "p95_ms" in search.updates(3, 2)["incremental"]
    assert search.updates(3, 2, changed=2)["changed"] == 2
    assert search.updates(3, 2, delete=True)["operation"] == "delete"
    assert [row["allowed"] for row in search.filters(3, 2)] == [1, 3]


def test_labelled_retrieval(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "release.md").write_text("# Release\nSQLite rollback plan\n", encoding="utf-8")
    queries = tmp_path / "queries.jsonl"
    queries.write_text('{"query":"SQLite rollback","path":"project/release.md","lines":[2]}\n', encoding="utf-8")
    result = search.retrieval(tmp_path, queries, [4, 8])
    for strategy in ("line", "file", "positional_4", "positional_8"):
        assert result[strategy]["file_hit_at_5"] == 1
        assert result[strategy]["evidence_recall_at_5"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_concurrent_shell_measurement(backend):
    row = await scaling.run(SimpleNamespace(files=8, backend=backend, repeats=1))
    assert row["case"] == "rg-8" and set(row["submissions"]) == {"storage", "engine"}
    assert [len(group["samples_ms"]) for group in row["scaling"]] == [1, 4, 8]
    assert all("p95_ms" in group["loop_lag"] for group in row["scaling"])
