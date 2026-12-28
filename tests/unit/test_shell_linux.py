"""Replay GNU/Linux results offline on Local and SQLite."""

from dataclasses import dataclass, field, replace

import pytest

from benchmark.performance.fixtures import BACKENDS, project
from reme.plugins.file_system.schema.shell import ShellRequest

pytestmark = pytest.mark.parametrize("backend", BACKENDS)
ROOT = "remefs://project"
INITIAL = {"a": "a\nb\na\n", "b": "old\n"}


@dataclass(frozen=True)
class Outcome:
    code: int = 0
    stdout: str = ""
    stderr: bool = False
    changes: dict[str, str | None] = field(default_factory=dict)


async def run(fs, scope, script):
    result = await fs.shell(ShellRequest(cmd=script.replace("@", ROOT)), scope=scope)
    assert not result.timed_out and not result.truncated, result
    return result


# @ follows the benchmark convention. Each row gives the script, the Linux
# result (Bash 5.3, coreutils 9.8). Every difference fails the test.
CASES = [
    ("echo hi | tee @/b", Outcome(stdout="hi\n", changes={"b": "hi\n"})),
    ("echo hi | tee -a @/b", Outcome(stdout="hi\n", changes={"b": "old\nhi\n"})),
    ("echo hi | tee @/b @/out", Outcome(stdout="hi\n", changes={"b": "hi\n", "out": "hi\n"})),
    ("grep -c absent @/a", Outcome(1, "0\n")),
    ("grep absent @/a | wc -l", Outcome(stdout="0\n")),
    ("cat @/no | wc -l", Outcome(0, "0\n", stderr=True)),
    ("ls -1 @", Outcome(stdout="a\nb\nd\n")),
    ("ls -p @", Outcome(stdout="a\nb\nd/\n")),
    ("du -b @/a", Outcome(stdout="6\t@/a\n")),
    ("tail -n +2 @/a", Outcome(stdout="b\na\n")),
    ("echo hi | tee", Outcome(stdout="hi\n")),
    ("echo hi | tee --append @/b", Outcome(stdout="hi\n", changes={"b": "old\nhi\n"})),
    ("echo hi | tee @/a @/d @/b", Outcome(1, "hi\n", stderr=True, changes={"a": "hi\n", "b": "hi\n"})),
    ("cat @/no @/b", Outcome(1, "old\n", stderr=True)),
    ("cat @/no @/a | wc -l", Outcome(0, "3\n", stderr=True)),
    ("grep -q old @/no @/b", Outcome(0, stderr=True)),
    ("rm @/no @/b", Outcome(1, stderr=True, changes={"b": None})),
    ("cp -f @/a @/b", Outcome(changes={"b": INITIAL["a"]})),
    ("mv -f @/a @/b", Outcome(changes={"a": None, "b": INITIAL["a"]})),
    ("mv -n @/a @/b", Outcome()),
    ("mv --update=none @/a @/b && echo ok", Outcome(stdout="ok\n")),
    ("mv --update=none-fail @/a @/b && echo bad", Outcome(1, stderr=True)),
    ("mv --update=none-fail @/a @/out", Outcome(changes={"a": None, "out": INITIAL["a"]})),
    ("mv -n @/missing @/b", Outcome(1, stderr=True)),
    ("ls @", Outcome(stdout="a\nb\nd\n")),
    ("ls @/a @/b", Outcome(stdout="@/a\n@/b\n")),
    ("ls @/missing @/a", Outcome(2, "@/a\n", stderr=True)),
    ("ls @/a @/missing", Outcome(2, "@/a\n", stderr=True)),
    ("ls @/a/ @/b", Outcome(2, "@/b\n", stderr=True)),
    ("ls @/missing @/d", Outcome(2, "@/d:\n", stderr=True)),
    ("ls @/a @", Outcome(stdout="@/a\n\n@:\na\nb\nd\n")),
    ("ls -T @/a", Outcome(2, stderr=True)),
    ("du --apparent-size @/a", Outcome(stdout="1\t@/a\n")),
    ("basename @/a a", Outcome(stdout="a\n")),
    ("grep -c a @/a @/a", Outcome(stdout="@/a:2\n@/a:2\n")),
    ("find @/missing @/a", Outcome(1, "@/a\n", stderr=True)),
    ("find @/a @/missing", Outcome(1, "@/a\n", stderr=True)),
    ("find @/a/ @/b", Outcome(1, "@/b\n", stderr=True)),
    ("find @/missing @/a -type f -print0", Outcome(1, "@/a\0", stderr=True)),
    ("find @ --name a", Outcome(1, stderr=True)),
    ("find @ -name=a", Outcome(1, stderr=True)),
    ("find @ -name a -o -name b -print0 | xargs -0 -n 1 echo | sort", Outcome(stdout="@/b\n")),
    ("diff @/a @/b", Outcome(1, "1,3c1\n< a\n< b\n< a\n---\n> old\n")),
    ("stat -c %s @/a", Outcome(stdout="6\n")),
    ("stat -c %s @/no @/b", Outcome(1, "4\n", stderr=True)),
    ("stat -c %Q @/a", Outcome(stdout="?\n")),
    ("set -C; echo hi 2>/dev/null > @/b", Outcome(1)),
    ("set -C; echo hi > @/b 2>/dev/null", Outcome(1, stderr=True)),
    ("head -n -1 @/a", Outcome(stdout="a\nb\n")),
    ("tail -c +2 @/b", Outcome(stdout="ld\n")),
    ("rm @/d @/b", Outcome(1, stderr=True, changes={"b": None})),
    ("mkdir @/a @/new", Outcome(1, stderr=True, changes={"new/": ""})),
    ("rmdir @/a @/d", Outcome(1, stderr=True, changes={"d/": None})),
    ("echo hi | tee @/a/ @/b", Outcome(1, "hi\n", stderr=True, changes={"b": "hi\n"})),
    ("cat @/a/ @/b", Outcome(1, "old\n", stderr=True)),
    ("stat -c %s @/a/ @/b", Outcome(1, "4\n", stderr=True)),
    (r"printf '%s\n' @/no @/b | xargs -n 1 cat", Outcome(123, "old\n", stderr=True)),
]


@pytest.mark.parametrize("script,linux", CASES, ids=[case[0] for case in CASES])
async def test_linux_shell(tmp_path, backend, script, linux):
    async with project(backend, tmp_path) as (fs, scope):
        async with fs.files(scope=scope) as files:
            await files.mkdir(f"{ROOT}/d")
            for name, text in INITIAL.items():
                await files.write_bytes(f"{ROOT}/{name}", text.encode())

        result = await run(fs, scope, script)
        async with fs.files(scope=scope) as files:
            after = {}
            async for entry in files.iterdir(ROOT):
                if entry.kind == "directory":
                    assert not [child async for child in files.iterdir(entry.path)]
                    after[entry.path.name + "/"] = ""
                else:
                    after[entry.path.name] = (await files.collect(entry.path)).decode()

    before = {**INITIAL, "d/": ""}
    changes = {name: after.get(name) for name in before.keys() | after.keys() if after.get(name) != before.get(name)}
    assert {str(path) for path in result.changed_paths} == {f"{ROOT}/{name.rstrip('/')}" for name in changes}
    actual = Outcome(result.exit_code, result.stdout.replace(ROOT, "@"), bool(result.stderr), changes)
    assert actual == linux, result


@pytest.mark.parametrize(
    "script", ["stat --json @/a", "echo x | tee --create-only @/a", "echo x | tee --expected-version old @/a"]
)
async def test_unknown_options_have_no_effect(tmp_path, backend, script):
    async with project(backend, tmp_path) as (fs, scope):
        result = await run(fs, scope, "echo before > @/b; " + script)
        assert result.exit_code and result.stderr and not result.changed_paths
        assert result.error["code"] == "invalid_arguments"
        async with fs.files(scope=scope) as files:
            assert not [item async for item in files.iterdir(ROOT)]


async def test_noclobber_is_local_to_shell_redirects(tmp_path, backend):
    async with project(backend, tmp_path) as (fs, scope):
        assert (await run(fs, scope, "set -C && echo first > @/a")).exit_code == 0
        failed = await run(fs, scope, "set -C && echo bad > @/a && echo bad >> @/a")
        assert failed.exit_code == 1 and failed.stderr and not failed.changed_paths
        assert (await run(fs, scope, "cat @/a")).stdout == "first\n"
        for script in [
            "echo x > @/a",
            "set -C; echo x >| @/a",
            "set -C; set +C; echo x > @/a",
            "set -C | cat; echo x > @/a",
            "v=$(set -C); echo x > @/a",
            "set -C; echo x | tee @/a",
            "set -C; echo x >> @/a",
        ]:
            assert (await run(fs, scope, script)).exit_code == 0
        assert (await run(fs, scope, "cat @/a")).stdout == "x\nx\n"
        read_only = replace(scope, write_paths=())
        echo = await run(fs, read_only, "echo data | tee")
        assert echo.stdout == "data\n" and echo.exit_code == 0 and not echo.changed_paths
        denied = await run(fs, read_only, "echo bad | tee @/a")
        assert denied.error["code"] == "permission_denied" and not denied.changed_paths


async def test_competing_creates_and_stale_update(tmp_path, backend):
    import asyncio

    from reme.core.schema.file_system_error import FileSystemError
    from reme.plugins.file_system.schema.storage import WriteCondition

    async with project(backend, tmp_path) as (fs, scope):
        writes = await asyncio.gather(*(run(fs, scope, f"set -C && echo {n} > @/a") for n in range(2)))
        assert sorted(r.exit_code for r in writes) == [0, 1]
        path = f"{ROOT}/a"
        async with fs.files(scope=scope) as files:
            first = await files.read_blob(path)
            assert first.data == f"{next(i for i, r in enumerate(writes) if not r.exit_code)}\n".encode()
            await files.write_bytes(path, b"new")
            with pytest.raises(FileSystemError) as conflict:
                await files.write_bytes(path, b"stale", condition=WriteCondition.match(first.change_token))
            assert conflict.value.code == "file_conflict" and await files.collect(path) == b"new"


@pytest.mark.parametrize("writer", [">", "| tee"])
async def test_incomplete_input_preserves_target(tmp_path, backend, writer):
    async with project(backend, tmp_path) as (fs, scope):
        async with fs.files(scope=scope) as files:
            await files.write_bytes(f"{ROOT}/a", b"partial\n")
            await files.write_bytes(f"{ROOT}/b", b"original\n")
        failed = await run(fs, scope, f"cat @/a @/no {writer} @/b")
        assert failed.exit_code == 1 and failed.error["code"] == "not_found"
        assert failed.stderr and not failed.changed_paths
        async with fs.files(scope=scope) as files:
            assert await files.collect(f"{ROOT}/b") == b"original\n"


async def test_noclobber_error_follows_earlier_stderr_duplication(tmp_path, backend):
    async with project(backend, tmp_path) as (fs, scope):
        await run(fs, scope, "echo old > @/b")
        failed = await run(fs, scope, "set -C; echo hi 2>&1 > @/b")
        assert failed.exit_code == 1 and not failed.stderr
        assert "cannot overwrite" in failed.stdout and not failed.changed_paths
        assert [(stage["command"], stage["exit_code"]) for stage in failed.stages] == [("set", 0), ("echo", 1)]
        assert failed.stages[-1]["error"] == failed.error


async def test_static_errors_precede_all_writes(tmp_path, backend):
    async with project(backend, tmp_path) as (fs, scope):
        await run(fs, scope, "echo original > @/src")
        restricted = replace(scope, write_paths=[f"{ROOT}/out"])
        for command in (
            "echo bad | tee @/src",
            "mv @/src @/out",
            "cp @/out @/src",
            "rm @/src",
            "touch @/src",
            "mkdir @/locked",
            "rmdir @/locked",
        ):
            result = await run(fs, restricted, f"echo partial > @/out; if false; then {command}; fi")
            assert not result.changed_paths and result.error["code"] == "permission_denied", command
        invalid = await run(fs, restricted, "echo partial > @/out; stat -c %i @/src")
        assert not invalid.changed_paths and invalid.error["code"] == "invalid_arguments"
        copied = await run(fs, restricted, "cp @/src @/out; cat @/out")
        assert copied.stdout == "original\n"


@pytest.mark.parametrize("writer", [">", "| tee"])
async def test_early_close_preserves_prior_error(tmp_path, backend, writer):
    async with project(backend, tmp_path) as (fs, scope):
        async with fs.files(scope=scope) as files:
            await files.write_bytes(f"{ROOT}/a", b"first\n" + b"line\n" * 20000)
            await files.write_bytes(f"{ROOT}/b", b"keep\n")
        failed = await run(fs, scope, f"cat @/no @/a | head -n 1 {writer} @/b")
        assert failed.exit_code == 1 and failed.error["code"] == "not_found"
        assert failed.stderr and not failed.changed_paths
        async with fs.files(scope=scope) as files:
            assert await files.collect(f"{ROOT}/b") == b"keep\n"
        ok = await run(fs, scope, f"cat @/a | head -n 1 {writer} @/b")
        assert ok.exit_code == 0
        async with fs.files(scope=scope) as files:
            assert await files.collect(f"{ROOT}/b") == b"first\n"
