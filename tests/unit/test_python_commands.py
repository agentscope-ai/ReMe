"""Check that the WASI guest uses the Shell contract and its own restricted invocation."""

import json
import shlex
from types import SimpleNamespace

import pytest
from native_cases import invoke, storage_components

from reme_app.core import Caller
from reme.plugins.file_system import CallScope
from reme.plugins.file_system.components.file_system.python import worker
from reme.plugins.file_system.components.file_system.shell.registry import (
    PYTHON_COMMANDS,
    SPECS,
)

ROOT = "remefs://project"
FILE = ROOT + "/note.md"


async def test_methods_and_help_come_from_the_command_registry(make_app):
    assert PYTHON_COMMANDS == SPECS.keys() - {"python", "["}
    code = f"""
assert set(vars(reme)) == set({sorted(PYTHON_COMMANDS)!r})
for name in vars(reme):
    result = getattr(reme, name)("--help")
    assert type(result) is str and result and reme.exit_code == 0, (name, result)
"""
    async with make_app() as app:
        result = await invoke(app, "python", code=code)
        assert result.success, result.answer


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
        ["sort", "-u", FILE],
        ["sort", "-u", FILE, ROOT + "/missing"],
        ["cat", FILE, ROOT + "/缺失"],
        ["awk", "{print; exit 2}", FILE],
        ["xargs", "false"],
        ["wc", "-l", FILE],
    ]
    async with make_app(components=storage_components(storage)) as app:
        assert (await invoke(app, "shell", cmd=f"echo 'TODO trace: 中文' > {FILE}")).success
        code = f"""
import json
from subprocess import CalledProcessError
for name, *args in {cases!r}:
    try:
        stdout = getattr(reme, name)(*args)
        assert type(stdout) is str
        stderr = ""
    except CalledProcessError as exc:
        assert exc.returncode == reme.exit_code and exc.cmd == [name, *args]
        stdout, stderr = exc.output, exc.stderr
    print(json.dumps([stdout, stderr, reme.exit_code]))
"""
        result = await invoke(app, "python", code=code)
        assert result.success and not result.metadata["reme_python"]["stderr"], result.answer
        for argv, row in zip(cases, result.answer.splitlines(), strict=True):
            shell = await invoke(app, "shell", cmd=shlex.join(argv))
            expected = shell.metadata["reme_shell"]
            assert json.loads(row) == [expected[k] for k in ("stdout", "stderr", "exit_code")], argv


async def test_input_output_and_write_receipts(make_app, storage):
    code = f"""
from subprocess import CalledProcessError
p = {FILE!r}
assert reme.tee(p, stdin="first\\n") == "first\\n"
assert reme.stat("-c", "%s", p) == "6\\n"
assert reme.tee("--append", p, stdin="second\\n") == "second\\n"
for args in [("stat", "--json"), ("tee", "--create-only"), ("tee", "--expected-version", "old")]:
    try:
        getattr(reme, args[0])(*args[1:], p, stdin="stale")
    except CalledProcessError as exc:
        assert exc.returncode == 2 and exc.stderr
    else:
        raise AssertionError(args)
assert reme.cat(p) == "first\\nsecond\\n"
assert reme.rg("first") and reme.exit_code == 0
assert reme.rg("first", stdin="") == "" and reme.exit_code == 1
assert reme.sort("-u", stdin="b\\na\\nb\\n") == "a\\nb\\n"
assert reme.base64("-w", "0", stdin=bytes([0, 255, 10])) == "AP8K"
"""
    async with make_app(components=storage_components(storage)) as app:
        result = await invoke(app, "python", code=code)
        assert result.success, result.answer
        outer = result.metadata["reme_python"]
        assert outer["changed_paths"] == [FILE]
        assert outer["stages"] == [] and not outer["stderr"] and not outer["stdout"]
        assert (await invoke(app, "shell", cmd=f"cat {FILE}")).answer == "first\nsecond\n"


async def test_command_result_is_text_with_separate_status(make_app):
    code = r"""
import json
text = reme.printf("%s", "中文\n  hello\n\n")
assert type(text) is str and text == "中文\n  hello\n\n"
assert text.splitlines() == ["中文", "  hello", ""]
assert text.strip().endswith("hello") and text[:2] == "中文"
assert json.loads(json.dumps(text)) == text
assert reme.grep("hello", stdin=text) == "  hello\n"
assert reme.printf("%s", text) == text
assert reme.grep("-q", "hello", stdin=text) == "" and reme.exit_code == 0
assert reme.grep("-q", "absent", stdin=text) == "" and reme.exit_code == 1
assert reme.grep("-c", "absent", stdin=text) == "0\n" and reme.exit_code == 1
assert reme.test("-e", "remefs://project/absent.md") == "" and reme.exit_code == 1
assert reme.true() == "" and reme.exit_code == 0
print(text, end="")
"""
    async with make_app() as app:
        for job, args in [("python", {"code": code}), ("shell", {"cmd": shlex.join(["python", "-c", code])})]:
            result = await invoke(app, job, **args)
            assert result.success, result.answer
            assert result.answer == "中文\n  hello\n\n"


async def test_successful_warning_and_user_exception_stay_separate(make_app):
    async with make_app() as app:
        assert (await invoke(app, "shell", cmd=f"echo match > {FILE}")).success
        code = f"print(reme.grep('-q', 'match', '{FILE}.missing', '{FILE}'), reme.exit_code)"
        warning = await invoke(app, "python", code=code)
        data = warning.metadata["reme_python"]
        assert warning.success and data["stdout"] == " 0\n"
        assert data["stderr"] == f"not found: {FILE}.missing\n"
        code = "from subprocess import CalledProcessError\nraise CalledProcessError(12, ['other'], stderr=b'error')"
        failed = await invoke(app, "python", code=code)
        data = failed.metadata["reme_python"]
        assert not failed.success and data["exit_code"] == 1 and "CalledProcessError" in data["stderr"]
        assert "TypeError" not in data["stderr"]


async def test_command_grants_apply_to_direct_nested_and_raw_requests(make_app):
    components = storage_components("local", commands=["cat", "echo", "rg", "xargs", "python"])
    async with make_app(components=components) as app:
        fs = await app.component("file_system")
        assert (await invoke(app, "shell", cmd=f"echo ok > {FILE}")).success
        scope = CallScope([ROOT], [ROOT], commands=["grep", "rg", "xargs"])
        code = f"""
from _host import call
import json
from subprocess import CalledProcessError
assert set(vars(reme)) == {{"rg", "xargs"}}
assert reme.rg("ok", {FILE!r}) == "ok\\n"
for name in ["cat", "grep", "python", "rm"]:
    try:
        reme.xargs(name, stdin={FILE!r})
    except CalledProcessError as exc:
        assert exc.returncode == 2 and exc.stderr
    else:
        raise AssertionError(name)
    raw = call(json.dumps({{"argv": [name, {FILE!r}]}}).encode())
    assert json.loads(raw.split(b"\\n", 1)[0])["error"] == "permission_denied"
for raw in [b'{{"argv":[]}}', b'{{"argv":["rg"],"stdin":"##"}}', b'{{"argv":["rg",3]}}']:
    assert json.loads(call(raw).split(b"\\n", 1)[0])["error"] == "invalid_request"
"""
        direct = await fs.python({"code": code}, scope=scope)
        assert direct.exit_code == 0, direct.stderr
        nested = await fs.shell(
            {"cmd": shlex.join(["python", "-c", code])}, scope=CallScope([ROOT], [ROOT], nested_python=scope)
        )
        assert nested.exit_code == 0, nested.stderr
        assert (await invoke(app, "shell", cmd=f"cat {FILE}")).answer == "ok\n"


async def test_display_limits_and_shared_command_budget(make_app):
    components = storage_components("local", limits={"display_bytes": 80, "max_commands": 2})
    async with make_app(components=components) as app:
        code = """r = reme.echo("x" * 100)
assert r == "x" * 100 + "\\n"
print(reme.echo("fresh"), end="")"""
        result = await invoke(app, "python", code=code)
        assert result.success and result.answer == "fresh\n"
        exceeded = await invoke(app, "python", code=code + '\nreme.echo("over")')
        assert not exceeded.success
        assert exceeded.metadata["reme_python"]["error"]["code"] == "limit_exceeded"


async def test_complete_command_output_and_bounded_previews(make_app, storage):
    code = r"""
source = "".join("%07d\n" % n for n in range(9999, -1, -1))
tasks = reme.sort("-u", stdin=source + source)
assert len(tasks) == 80000 and tasks.endswith("0009999\n")
assert reme.tee("remefs://project/note.md", stdin=tasks) == tasks
print(tasks, end="")
"""
    async with make_app(components=storage_components(storage)) as app:
        preview = await invoke(app, "python", code=code)
        assert preview.success, preview.answer
        assert preview.metadata["reme_python"]["truncated"] and len(preview.answer) == 65536
        assert preview.metadata["reme_python"]["changed_paths"] == [FILE]
        expected = "".join("%07d\n" % n for n in range(10000))
        for protocol in ("cli", "http", "mcp"):
            for job, args in [
                ("shell", {"cmd": f"sort -u {FILE}"}),
                ("python", {"code": f"print(reme.cat('{FILE}'), end='')"}),
            ]:
                response = await app.job_manager.call(job, args, Caller(protocol=protocol))
                assert response.success, response.answer
                data = response.metadata["reme_" + job]
                assert data["truncated"] is (protocol == "mcp")
                assert data["stdout"] == (expected[:65536] if protocol == "mcp" else expected)


async def test_full_size_text_round_trip_in_the_sandbox(make_app):
    # Escaping the whole stream as JSON multiplies the memory needed to decode it.
    code = r"""
text = "\x01" * (8 * 1024 * 1024 - 4) + "\U0001f600"
assert reme.tee("remefs://project/输出", stdin=text) == text
"""
    async with make_app() as app:
        result = await invoke(app, "python", code=code)
        assert result.success, result.metadata["reme_python"]["stderr"]


async def test_shell_substitutions_and_cli_use_execution_limits(make_app):
    components = storage_components("local", limits={"display_bytes": 8, "max_pipe_bytes": 128})
    async with make_app(components=components) as app:
        count = await invoke(app, "shell", cmd='echo "$(echo 123456789)" | wc -c')
        assert count.success and count.answer == "10\n"
        # Two separate writes form a single UTF-8 character.
        split = await invoke(app, "shell", cmd="echo 5A== | base64 -d; echo uK0= | base64 -d")
        assert split.success and split.answer == "中"
        args = {"cmd": "echo -n " + "x" * 126 + "; echo ww== | base64 -d; echo qQ== | base64 -d"}
        split = await app.job_manager.call("shell", args, Caller(protocol="cli"))
        assert split.success and split.answer == "x" * 126 + "é"
        for size in (128, 129):
            args = {"cmd": "echo -n " + "x" * size}
            result = await app.job_manager.call("shell", args, Caller(protocol="http"))
            data = result.metadata["reme_shell"]
            if size == 128:
                assert result.success and data["stdout"] == "x" * size and not data["truncated"]
            else:
                assert not result.success and not data["stdout"] and data["error"]["code"] == "limit_exceeded"


async def test_capture_limit_stops_the_script_before_a_later_write(make_app):
    components = storage_components("local", limits={"display_bytes": 32, "max_pipe_bytes": 128})
    async with make_app(components=components) as app:
        assert (await invoke(app, "shell", cmd=f"echo original > {FILE}")).success
        for cmd in [
            "echo " + "x" * 128,
            "echo " + "x" * 88 + "; echo " + "y" * 40,
            "echo " + "x" * 110 + f"; cat {FILE}.missing || true",
            "echo " + "/" * 60 + " | base64 -d",  # 45 invalid bytes expand to 135 bytes of UTF-8.
            "echo -n " + "x" * 128 + "; echo 5A== | base64 -d",
            "echo -n " + "x" * 126 + "; echo 5A== | base64 -d",
        ]:
            args = {"cmd": f"{cmd} && echo overwritten > {FILE}"}
            result = await app.job_manager.call("shell", args, Caller(protocol="cli"))
            data = result.metadata["reme_shell"]
            assert not result.success and data["error"]["code"] == "limit_exceeded"
            assert not data["stdout"] and not data["changed_paths"]
            assert (await invoke(app, "shell", cmd=f"cat {FILE}")).answer == "original\n"


async def test_head_cutting_a_utf8_character_cannot_delete_the_source(make_app, storage):
    components = storage_components(storage, limits={"max_pipe_bytes": 128})
    async with make_app(components=components) as app:
        text = "x" * 127 + "中"
        assert (await invoke(app, "shell", cmd=f"echo -n {text} > {FILE}")).success
        for protocol in ("cli", "http"):
            args = {"cmd": f"head -c 128 {FILE} && rm {FILE}"}
            result = await app.job_manager.call("shell", args, Caller(protocol=protocol))
            data = result.metadata["reme_shell"]
            assert not result.success and data["error"]["code"] == "limit_exceeded"
            assert not data["stdout"] and not data["changed_paths"]
            assert (await invoke(app, "shell", cmd=f"cat {FILE}")).answer == text


def test_worker_drains_stderr_before_sending_a_file_request(monkeypatch):
    from wasi_python import _outputs

    tail = b"x" * 127 + b"\xe4"
    frames = []

    def delayed_capture(wasi, stdout, stderr):
        # The reader only delivers the guest's earlier write when explicitly drained.
        return SimpleNamespace(settle=lambda: stderr.write(tail))

    def run(argv, *, host, **kwargs):
        _outputs._capture(None, _outputs._Stream("stdout", 128), _outputs._Stream("stderr", 128))
        host(b"write")
        return SimpleNamespace(trapped=False, exit_code=0)

    monkeypatch.setattr(_outputs, "_capture", delayed_capture)
    monkeypatch.setattr(worker, "_receive", lambda kind: b"")
    monkeypatch.setattr(worker, "_send", lambda kind, data: frames.append((kind, data)))
    config = dict(code="", commands=[], message_bytes=128, output_bytes=128, memory_bytes=0, merge_stderr=False)
    worker.execute(run, "", config)
    assert frames[:2] == [(worker.Message.STDERR, tail), (worker.Message.REQUEST, b"write")]
    assert _outputs._capture is delayed_capture


async def test_pending_utf8_is_checked_before_python_writes(make_app, storage):
    components = storage_components(storage, limits={"max_pipe_bytes": 128})
    async with make_app(components=components) as app:
        assert (await invoke(app, "shell", cmd=f"echo original > {FILE}")).success
        for code in [
            f"reme.tee('{FILE}', stdin=b'x'*127 + b'\\xe4')",
            f"reme.tee('{FILE}', stdin=b'x'*124 + b'\\xed\\xa0')",
            f"import sys\nsys.stderr.buffer.write(b'x'*127 + b'\\xe4')\nreme.tee('{FILE}', stdin='bad')",
            f"import sys\nsys.stderr.buffer.write(b'x'*129)\nreme.tee('{FILE}', stdin='bad')",
        ]:
            result = await app.job_manager.call("python", {"code": code}, Caller(protocol="cli"))
            data = result.metadata["reme_python"]
            assert not result.success and data["error"]["code"] == "limit_exceeded"
            assert not data["changed_paths"]
            assert (await invoke(app, "shell", cmd=f"cat {FILE}")).answer == "original\n"


async def test_failed_composite_cannot_supply_a_python_writer(make_app):
    async with make_app() as app:
        assert (await invoke(app, "shell", cmd=f"echo original > {FILE}")).success
        for job, args in [
            ("shell", {"cmd": f"echo values | xargs false | tee {FILE}"}),
            ("python", {"code": f"reme.tee('{FILE}', stdin=reme.xargs('false', stdin='values'))"}),
        ]:
            result = await invoke(app, job, **args)
            data = result.metadata["reme_" + job]
            assert not result.success and data["exit_code"] == 123
            assert not data["changed_paths"] and not data["stderr"]
            assert (await invoke(app, "shell", cmd=f"cat {FILE}")).answer == "original\n"


async def test_failed_awk_cannot_overwrite_its_input(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        text = "a 1\nb\nc 3\n"
        assert (await invoke(app, "shell", cmd=f"printf '{text}' > {FILE}")).success
        script = "NF != 2 {exit 2} {print}"
        code = f"p = {FILE!r}\nreme.tee(p, stdin=reme.awk({script!r}, p))"
        awk = f"awk '{script}' {FILE}"
        for job, args in [
            ("python", {"code": code}),
            ("shell", {"cmd": shlex.join(["python", "-c", code])}),
            ("shell", {"cmd": f"{awk} | tee {FILE}"}),
            ("shell", {"cmd": f"{awk} > {FILE}"}),
            ("shell", {"cmd": f"{awk} | head -n 1 | tee -a {FILE}"}),
            ("shell", {"cmd": f"{awk} | head -n 1 > {FILE}"}),
        ]:
            result = await invoke(app, job, **args)
            data = result.metadata["reme_" + job]
            assert not result.success and data["exit_code"] == 2
            assert not data["changed_paths"]
            assert (await invoke(app, "shell", cmd=f"cat {FILE}")).answer == text

        assert (await invoke(app, "shell", cmd=f"{awk} | cat")).answer == "a 1\n"
        success = await invoke(app, "shell", cmd=f"awk '{{print}}' {FILE} | head -n 1 > {FILE}")
        assert success.success and (await invoke(app, "shell", cmd=f"cat {FILE}")).answer == "a 1\n"


async def test_incomplete_input_never_reaches_python_writer(make_app):
    components = storage_components("local", limits={"display_bytes": 80, "max_pipe_bytes": 128})
    async with make_app(components=components) as app:
        assert (await invoke(app, "shell", cmd=f"echo original > {FILE}")).success
        for source in [f"reme.cat('{FILE}', '{FILE}.missing')", "reme.echo('x' * 128)"]:
            code = f"reme.tee('{FILE}', stdin={source})"
            for job, args in [("python", {"code": code}), ("shell", {"cmd": shlex.join(["python", "-c", code])})]:
                result = await invoke(app, job, **args)
                data = result.metadata["reme_" + job]
                assert not result.success and data["stderr"] and not data["changed_paths"]
                if "missing" in source:
                    assert data["exit_code"] == 1 and "not found" in data["stderr"]
                else:
                    assert data["error"]["code"] == "limit_exceeded"
                assert (await invoke(app, "shell", cmd=f"cat {FILE}")).answer == "original\n"


async def test_component_allowlist_is_shared_without_enabling_nested_python(make_app):
    async with make_app(components=storage_components("local", commands=["cat", "grep"])) as app:
        assert not (await invoke(app, "shell", cmd="echo ok")).success
        assert not (await invoke(app, "shell", cmd="python -c 'print(1)'")).success
        assert (await invoke(app, "shell", cmd="grep --help")).success
        assert not (await invoke(app, "shell", cmd="rg --help")).success
        result = await invoke(app, "python", code="print(sorted(vars(reme)))")
        assert result.success and result.answer == "['cat', 'grep']\n"


async def test_step_commands_narrow_direct_and_nested_access(make_app):
    components = storage_components("local", commands=["python", "cat", "echo", "grep", "rg"])
    shell = {"backend": "fs_shell_step", "settings": {"commands": ["python", "echo", "cat", "rg", "ls"]}}
    python = {"backend": "fs_python_step", "settings": {"commands": ["cat", "grep", "rg", "ls"]}}
    jobs = {"shell": {"steps": [shell]}, "python": {"steps": [python]}}
    async with make_app(components=components, jobs=jobs) as app:
        assert (await invoke(app, "shell", cmd="echo ok")).answer == "ok\n"
        assert not (await invoke(app, "shell", cmd="grep --help")).success
        assert not (await invoke(app, "shell", cmd="ls --help")).success
        code = "print(sorted(vars(reme)))"
        direct = await invoke(app, "python", code=code)
        assert direct.success and direct.answer == "['cat', 'grep', 'rg']\n"
        for prefix in ("", "echo ok | "):
            nested = await invoke(app, "shell", cmd=prefix + shlex.join(["python", "-c", code]))
            assert nested.success and nested.answer == "['cat', 'rg']\n"


async def test_empty_component_allowlist_disables_commands_but_not_computation(make_app):
    async with make_app(components=storage_components("local", commands=[])) as app:
        result = await invoke(app, "python", code="print(sorted(vars(reme)), 6 * 7)")
        assert result.success and result.answer == "[] 42\n"
        assert not (await invoke(app, "shell", cmd="echo hello")).success


async def test_python_job_paths_also_restrict_nested_calls(make_app):
    jobs = {"python": {"allowed_paths": ["remefs://global"]}}
    async with make_app(jobs=jobs) as app:
        assert (await invoke(app, "shell", cmd=f"echo private > {FILE}")).success
        assert (await invoke(app, "shell", cmd=f"cat {FILE}")).answer == "private\n"
        code = f"reme.cat('{FILE}')"
        direct = await invoke(app, "python", code=code)
        nested = await invoke(app, "shell", cmd=shlex.join(["python", "-c", code]))
        for result, name in [(direct, "reme_python"), (nested, "reme_shell")]:
            assert not result.success and result.metadata[name]["exit_code"] == 2
            assert "not authorized" in result.metadata[name]["stderr"]


async def test_empty_python_step_does_not_restrict_shell(make_app):
    jobs = {"python": {"steps": [{"backend": "fs_python_step", "settings": {"commands": []}}]}}
    async with make_app(jobs=jobs) as app:
        code = "print(sorted(vars(reme)))"
        assert (await invoke(app, "python", code=code)).answer == "[]\n"
        assert (await invoke(app, "shell", cmd=shlex.join(["python", "-c", code]))).answer == "[]\n"
        assert (await invoke(app, "shell", cmd="echo hello")).answer == "hello\n"


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"commands": ["missing_command"]}, "missing_command"),
        ({"python": {"max_host_call": []}}, "max_host_call"),
    ],
)
async def test_invalid_component_grants_fail_closed(make_app, settings, message):
    with pytest.raises(ValueError, match=message):
        async with make_app(components=storage_components("local", **settings)):
            pytest.fail("invalid component grant accepted")


@pytest.mark.parametrize("job", ["shell", "python"])
@pytest.mark.parametrize(
    "settings, message",
    [
        ({"commands": ["missing_command"]}, "commands"),
        ({"commands": "cat"}, "commands"),
        ({"comands": []}, "comands"),
        ({"read_path": []}, "read_path"),
    ],
)
async def test_invalid_step_grants_fail_closed(make_app, job, settings, message):
    step = {"backend": f"fs_{job}_step", "settings": settings}
    with pytest.raises(ValueError, match=message):
        async with make_app(jobs={job: {"steps": [step]}}):
            pytest.fail("invalid Step grant accepted")


async def test_inner_diagnostics_and_writes_survive_an_outer_script_error(make_app):
    code = f"""
reme.tee("{FILE}", stdin="one")
print(reme.cat("{FILE}"))
reme.tee("--unknown", "{FILE}", stdin="two")
"""
    async with make_app() as app:
        result = await invoke(app, "python", code=code)
        outer = result.metadata["reme_python"]
        assert not result.success and outer["exit_code"] == 2
        assert outer["changed_paths"] == [FILE] and "--unknown" in outer["stderr"]
        assert outer["stdout"] == "one\n"
        assert (await invoke(app, "shell", cmd=f"cat {FILE}")).answer == "one"
