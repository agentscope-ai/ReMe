"""Check that the WASI guest uses the Shell contract and its own restricted invocation."""

import json
import shlex

import pytest

from reme.components.file_system import CallScope
from reme.components.file_system.shell.registry import PYTHON_COMMANDS, SPECS

pytestmark = pytest.mark.asyncio
ROOT = "remefs://project"
FILE = ROOT + "/note.md"


def backend(storage, **options):
    return {
        "storage": {storage: {"backend": storage}},
        "file_system": {"default": {"storage": storage, **options}},
    }


async def test_methods_and_help_come_from_the_command_registry(make_app):
    assert PYTHON_COMMANDS == SPECS.keys() - {"python", "["}
    code = f"""
assert set(vars(reme)) == set({sorted(PYTHON_COMMANDS)!r})
for name in vars(reme):
    result = getattr(reme, name)("--help")
    assert isinstance(result, str) and result and result.exit_code == 0 and not result.stderr, (name, result)
"""
    async with make_app() as app:
        result = await app.run_job("python", code=code)
        assert result.success, result.answer


@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_literal_argv_and_shell_results_match(make_app, storage):
    cases = [
        ["cat", "-n", FILE],
        ["ls", "-a", ROOT],
        ["find", ROOT, "-type", "f", "-name", "*.md"],
        ["stat", FILE],
        ["stat", "--json", FILE],
        ["grep", "-n", "^TODO ", FILE],
        ["grep", "-q", "absent", FILE],
        ["grep", "-c", "absent", FILE],
        ["grep", "-c", "TODO", FILE],
        ["grep", "-c", "[", FILE],
        ["grep", "-c", "TODO", ROOT + "/missing"],
        ["rg", "--fixed-strings", "TODO", FILE],
        ["test", "!", "-f", FILE],
        ["od", "-c", FILE],
        ["true"],
        ["false"],
        ["grep", "-h", "TODO", FILE],
        ["grep", "TODO", ROOT],
        ["grep", "-rn", "TODO", ROOT],
        ["rg", "-0", "-n", "-g", "*.md", "^TODO ", ROOT],
        ["cat", ROOT + "/missing"],
        ["echo", "a b", "$name", "$(ls)", "|", ">", FILE, "*.md", ""],
        ["head", "-n", "1", FILE],
        ["wc", "-l", FILE],
    ]
    async with make_app(components=backend(storage)) as app:
        assert (await app.run_job("shell", cmd=f"echo 'TODO trace: 中文' > {FILE}")).success
        code = f"""
import json
for name, *args in {cases!r}:
    result = getattr(reme, name)(*args)
    print(json.dumps(dict(stdout=result, **vars(result))))
"""
        result = await app.run_job("python", code=code)
        assert result.success and not result.metadata["reme_python"]["stderr"], result.answer
        for argv, row in zip(cases, result.answer.splitlines(), strict=True):
            shell = await app.run_job("shell", cmd=shlex.join(argv))
            expected = dict(shell.metadata["reme_shell"])
            actual = json.loads(row)
            assert actual.pop("duration_ms") >= 0
            expected.pop("duration_ms")
            assert actual == expected, argv


@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_input_output_and_write_receipts(make_app, storage):
    code = f"""
import json
p = {FILE!r}
created = reme.tee("--create-only", p, stdin="first\\n")
assert created.exit_code == 0 and created.changed_paths == [p]
conflict = reme.tee("--create-only", p, stdin="second")
assert conflict.exit_code == 2 and conflict.stderr and conflict == "second"
assert not conflict.changed_paths
version = json.loads(reme.stat("--json", p))["version"]
assert reme.tee("-a", p, stdin="second\\n").exit_code == 0
stale = reme.tee("--expected-version", version, p, stdin="stale")
assert stale.error["code"] == "file_conflict" and not stale.changed_paths
read = reme.cat(p)
assert read == "first\\nsecond\\n" and not read.stderr and not read.changed_paths
assert len(read.stages) == 1 and read.stages[0]["command"] == "cat"
assert reme.rg("first").exit_code == 0
assert reme.rg("first", stdin="").exit_code == 1
assert reme.sort("-u", stdin="b\\na\\nb\\n") == "a\\nb\\n"
assert reme.base64("-w", "0", stdin=bytes([0, 255, 10])) == "AP8K"
"""
    async with make_app(components=backend(storage)) as app:
        result = await app.run_job("python", code=code)
        assert result.success, result.answer
        outer = result.metadata["reme_python"]
        assert outer["changed_paths"] == [FILE]
        assert outer["stages"] == [] and not outer["stderr"] and not outer["stdout"]
        assert (await app.run_job("shell", cmd=f"cat {FILE}")).answer == "first\nsecond\n"


async def test_command_result_is_text_with_separate_status(make_app):
    code = r"""
import json
text = reme.printf("%s", "中文\n  hello\n\n")
assert isinstance(text, str) and text == "中文\n  hello\n\n"
assert text.splitlines() == ["中文", "  hello", ""]
assert text.strip().endswith("hello") and text[:2] == "中文"
assert json.loads(json.dumps(text)) == text
assert reme.grep("hello", stdin=text) == "  hello\n"
assert reme.printf("%s", text) == text
assert text.exit_code == 0 and not text.stderr and not text.truncated
assert not hasattr(text, "stdout")
quiet = reme.grep("-q", "hello", stdin=text)
missing = reme.grep("absent", stdin=text)
failed = reme.cat("remefs://project/absent.md")
assert quiet == missing == failed == ""
assert quiet.exit_code == 0 and missing.exit_code == 1
assert failed.exit_code == 2 and failed.stderr and failed.error
print(text, end="")
"""
    async with make_app() as app:
        for job, args in [("python", {"code": code}), ("shell", {"cmd": shlex.join(["python", "-c", code])})]:
            result = await app.run_job(job, **args)
            assert result.success, result.answer
            assert result.answer == "中文\n  hello\n\n"


async def test_command_grants_apply_to_direct_nested_and_raw_requests(make_app):
    components = backend("local", commands=["cat", "echo", "rg", "xargs", "python"])
    async with make_app(components=components) as app:
        fs = app.context.components["file_system"]["default"]
        assert (await app.run_job("shell", cmd=f"echo ok > {FILE}")).success
        scope = CallScope([ROOT], [ROOT], commands=["grep", "rg", "xargs"])
        code = f"""
from _host import call
import json
assert set(vars(reme)) == {{"rg", "xargs"}}
assert reme.rg("ok", {FILE!r}) == "ok\\n"
for name in ["cat", "grep", "python", "rm"]:
    result = reme.xargs(name, stdin={FILE!r})
    assert result.error["code"] == "permission_denied", result
    raw = call(json.dumps({{"argv": [name, {FILE!r}]}}).encode())
    assert json.loads(raw)["error"]["code"] == "permission_denied"
for raw in [b'{{"argv":[]}}', b'{{"argv":["rg"],"stdin":"##"}}', b'{{"argv":["rg",3]}}']:
    assert json.loads(call(raw))["error"]["code"] == "invalid_request"
"""
        direct = await fs.python({"code": code}, scope=scope)
        assert direct.exit_code == 0, direct.stderr
        nested = await fs.shell(
            {"cmd": shlex.join(["python", "-c", code])}, scope=CallScope([ROOT], [ROOT], nested_python=scope)
        )
        assert nested.exit_code == 0, nested.stderr
        assert (await app.run_job("shell", cmd=f"cat {FILE}")).answer == "ok\n"


async def test_display_limits_and_shared_command_budget(make_app):
    components = backend("local", limits={"display_bytes": 80, "max_commands": 2})
    async with make_app(components=components) as app:
        code = """r = reme.echo("x" * 100)
assert r.truncated and r == "x" * 80
print(reme.echo("fresh"), end="")"""
        result = await app.run_job("python", code=code)
        assert result.success and result.answer == "fresh\n"
        exceeded = await app.run_job("python", code=code + '\nreme.echo("over")')
        assert not exceeded.success
        assert exceeded.metadata["reme_python"]["error"]["code"] == "limit_exceeded"


async def test_component_allowlist_is_shared_without_enabling_nested_python(make_app):
    async with make_app(components=backend("local", commands=["cat", "grep"])) as app:
        assert not (await app.run_job("shell", cmd="echo ok")).success
        assert not (await app.run_job("shell", cmd="python -c 'print(1)'")).success
        assert (await app.run_job("shell", cmd="grep --help")).success
        assert not (await app.run_job("shell", cmd="rg --help")).success
        result = await app.run_job("python", code="print(sorted(vars(reme)))")
        assert result.success and result.answer == "['cat', 'grep']\n"


async def test_step_commands_narrow_direct_and_nested_access(make_app):
    components = backend("local", commands=["python", "cat", "echo", "grep", "rg"])
    shell = {"backend": "fs_shell_step", "commands": ["python", "echo", "cat", "rg", "ls"]}
    python = {"backend": "fs_python_step", "commands": ["cat", "grep", "rg", "ls"]}
    jobs = {"shell": {"steps": [shell]}, "python": {"steps": [python]}}
    async with make_app(components=components, jobs=jobs) as app:
        assert (await app.run_job("shell", cmd="echo ok")).answer == "ok\n"
        assert not (await app.run_job("shell", cmd="grep --help")).success
        assert not (await app.run_job("shell", cmd="ls --help")).success
        code = "print(sorted(vars(reme)))"
        direct = await app.run_job("python", code=code)
        assert direct.success and direct.answer == "['cat', 'grep', 'rg']\n"
        for prefix in ("", "echo ok | "):
            nested = await app.run_job("shell", cmd=prefix + shlex.join(["python", "-c", code]))
            assert nested.success and nested.answer == "['cat', 'rg']\n"


async def test_empty_component_allowlist_disables_commands_but_not_computation(make_app):
    async with make_app(components=backend("local", commands=[])) as app:
        result = await app.run_job("python", code="print(sorted(vars(reme)), 6 * 7)")
        assert result.success and result.answer == "[] 42\n"
        assert not (await app.run_job("shell", cmd="echo hello")).success


async def test_python_job_paths_also_restrict_nested_calls(make_app):
    jobs = {"python": {"allowed_paths": ["global"]}}
    async with make_app(jobs=jobs) as app:
        assert (await app.run_job("shell", cmd=f"echo private > {FILE}")).success
        assert (await app.run_job("shell", cmd=f"cat {FILE}")).answer == "private\n"
        code = f"assert reme.cat('{FILE}').exit_code != 0"
        direct = await app.run_job("python", code=code)
        nested = await app.run_job("shell", cmd=shlex.join(["python", "-c", code]))
        assert direct.success and nested.success, (direct.answer, nested.answer)


async def test_empty_python_step_does_not_restrict_shell(make_app):
    jobs = {"python": {"steps": [{"backend": "fs_python_step", "commands": []}]}}
    async with make_app(jobs=jobs) as app:
        code = "print(sorted(vars(reme)))"
        assert (await app.run_job("python", code=code)).answer == "[]\n"
        assert (await app.run_job("shell", cmd=shlex.join(["python", "-c", code]))).answer == "[]\n"
        assert (await app.run_job("shell", cmd="echo hello")).answer == "hello\n"


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"commands": ["missing_command"]}, "missing_command"),
        ({"python": {"max_host_call": []}}, "max_host_call"),
    ],
)
async def test_invalid_component_grants_fail_closed(make_app, settings, message):
    with pytest.raises(ValueError, match=message):
        async with make_app(components=backend("local", **settings)):
            pytest.fail("invalid component grant accepted")


@pytest.mark.parametrize("job", ["shell", "python"])
@pytest.mark.parametrize(
    "settings, message",
    [
        ({"commands": ["missing_command"]}, "missing_command"),
        ({"commands": "cat"}, "commands"),
        ({"comands": []}, "comands"),
        ({"read_path": []}, "read_path"),
    ],
)
async def test_invalid_step_grants_fail_closed(make_app, job, settings, message):
    step = {"backend": f"fs_{job}_step", **settings}
    with pytest.raises(ValueError, match=message):
        async with make_app(jobs={job: {"steps": [step]}}):
            pytest.fail("invalid Step grant accepted")


async def test_inner_diagnostics_and_writes_survive_an_outer_script_error(make_app):
    code = f"""
created = reme.tee("--create-only", "{FILE}", stdin="one")
assert created.exit_code == 0
denied = reme.tee("--create-only", "{FILE}", stdin="two")
assert denied.stderr and denied.exit_code == 2
print(reme.cat("{FILE}"))
raise SystemExit(7)
"""
    async with make_app() as app:
        result = await app.run_job("python", code=code)
        outer = result.metadata["reme_python"]
        assert not result.success and outer["exit_code"] == 7
        assert outer["changed_paths"] == [FILE] and not outer["stderr"]
        assert outer["stdout"] == "one\n"
        assert (await app.run_job("shell", cmd=f"cat {FILE}")).answer == "one"
