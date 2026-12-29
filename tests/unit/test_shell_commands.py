"""Exercise Shell commands used by agents in isolated workspaces."""

import os
import shlex

import pytest
from native_cases import invoke, storage_components

from reme import ReMe
from reme_app.core import Caller
from reme.plugins.file_system import CallScope

ROOT = "remefs://project"
NOTE = ROOT + "/note.txt"


async def shell(app, cmd, code=0, **kwargs):
    result = await invoke(app, "shell", cmd=cmd, **kwargs)
    data = result.metadata["reme_shell"]
    assert data["exit_code"] == code, (cmd, data)
    return data["stdout"]


async def test_stat_text_and_formats(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        await shell(app, f"echo abc > {NOTE}")
        report = await shell(app, f"stat {NOTE} {ROOT}")
        assert report.startswith(f"  File: {NOTE}\n  Size: 4")
        assert "regular file" in report and f"  File: {ROOT}\n" in report and "directory" in report
        assert "Modify:" in report and "Access:" in report and "version" not in report
        assert "-c VALUE" in await shell(app, "stat --help")
        assert await shell(app, f"stat -c '%s %F %% %n' {NOTE}") == f"4 regular file % {NOTE}\n"
        assert (await shell(app, f"stat --format=%Y {NOTE}")).strip().isdecimal()
        assert await shell(app, f"stat -c %F {NOTE} {ROOT}") == "regular file\ndirectory\n"
        for flag in ("", "-c %s"):
            await shell(app, f"stat {flag} {NOTE}", 2, _allowed_paths=["remefs://global"])


@pytest.mark.parametrize("absent", [True, False])
async def test_only_shell_is_published(tmp_path, absent):
    jobs = {"python": {"expose": False}}
    if not absent:
        jobs["python"]["steps"] = [
            {"backend": "fs_python_step", "settings": {"commands": ["cat"], "read_paths": ["project_dir"]}}
        ]
    async with ReMe(plugins=["file-system"], workspace={"root": str(tmp_path)}, jobs=jobs) as app:
        assert "python" not in app.job_manager.public(Caller(protocol="http"))
        await shell(app, f"echo note > {NOTE}")
        for name in ("python", "python3"):
            code = f"print(reme.cat('{NOTE}'), end='')"
            assert await shell(app, shlex.join([name, "-c", code])) == "note\n"
            for form in ("", " -"):
                assert await shell(app, f"{name}{form} <<'PY'\n{code}\nPY") == "note\n"
            assert await shell(app, f"echo 4 | {name} -c 'import sys; print(int(sys.stdin.read())+1)'") == "5\n"
            assert "WASI" in await shell(app, f"{name} --help")
            if not absent:
                assert await shell(app, f"{name} -c 'print(sorted(vars(reme)))'") == "['cat']\n"
            cmd = f"{name} - <<'PY'\nreme.cat('{NOTE}')\nPY"
            assert await shell(app, cmd, 2, _allowed_paths=["remefs://global"]) == ""


@pytest.mark.parametrize(
    "options",
    [
        {"jobs": {"python": {"enabled": False}}},
        {"components": {"file_system": {"default": {"settings": {"commands": ["cat", "echo"]}}}}},
        {"jobs": {"shell": {"steps": [{"backend": "fs_shell_step", "settings": {"commands": ["cat"]}}]}}},
    ],
)
async def test_neither_interpreter_bypasses_denial(make_app, options):
    async with make_app(**options) as app:
        for name in ("python", "python3"):
            for cmd in (f"{name} -c 'print(1)'", f"{name} - <<'PY'\nprint(1)\nPY", f"echo hi | xargs {name} -c"):
                result = await invoke(app, "shell", cmd=cmd)
                assert not result.success and result.metadata["reme_shell"]["error"]["code"] == "permission_denied"


async def test_same_sandbox_permissions_and_static_source(make_app):
    async with make_app(
        components={"file_system": {"default": {"settings": {"commands": ["python3", "cat", "echo", "xargs"]}}}}
    ) as app:
        fs = await app.component("file_system")
        for name in ("python", "python3"):
            assert await shell(app, f"{name} -c 'print(sorted(vars(reme)))'") == "['cat', 'echo', 'xargs']\n"
            for cmd in (
                f"{name} -",
                f"{name} {NOTE}",
                f"echo bad | {name}",
                f"{name} <<PY\n$(echo bad)\nPY",
                f"{name} -c ''",
                f"echo input | xargs -I % {name} -c '%'",
            ):
                await shell(app, cmd, 2)
            result = await fs.shell({"cmd": f"{name} -c 'print(1)'"}, scope=CallScope([ROOT], python_enabled=False))
            assert result.error["code"] == "permission_denied"
            nested = CallScope([ROOT], nested_python=CallScope([ROOT], python_enabled=False))
            denied = await fs.shell({"cmd": f"{name} -c 'print(1)'"}, scope=nested)
            assert denied.error["code"] == "permission_denied"
            literal = shlex.join([name, "-c", 'print("__reme_dynamic_value__")'])
            assert await shell(app, literal) == "__reme_dynamic_value__\n"
            code = f"reme.xargs('{name}', '-c', 'print(1)', stdin='input')"
            assert await shell(app, shlex.join([name, "-c", code]), 2) == ""


async def test_conditionals_and_status(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        assert (
            await shell(
                app,
                """echo OK > remefs://project/a
printf 'WARN A\\nOK\\nWARN B\\n' > remefs://project/c
for name in a b c ; do
    p="remefs://project/$name"
    if [ ! -f "$p" ]; then echo MISSING; continue; fi
    n=$(rg -c WARN "$p" || true)
    echo "${n:-0}"
done""",
            )
            == "0\nMISSING\n2\n"
        )
        for cmd, expected in [
            ('echo $?; false; echo $?; true; echo "$?"', "0\n1\n0\n"),
            ("false || echo $?; true && echo $?", "1\n0\n"),
            ("true | false; echo $?; false | true; echo $?", "1\n0\n"),
            ('v=$(false); test "$?" -eq 1 && echo OK', "OK\n"),
            ("if false; then true; else echo $?; fi", "1\n"),
            ('n=""; echo ${n:-none} ${missing:-0}; n=3; echo "${n:-none}"', "none 0\n3\n"),
            ("echo '$? ${n:-0}'", "$? ${n:-0}\n"),
            (r"false; printf 'a\nb\n' | head -n $?", "a\n"),
            ("test ! ! -f remefs://project/a && echo OK", "OK\n"),
            ("[ ! -z yes ] && [ ! = ! ] && echo yes", "yes\n"),
            ("grep -c missing remefs://project/a; echo $?", "0\n1\n"),
            ('echo "x.y" | rg --fixed-strings "."', "x.y\n"),
            ('echo "x.y" | grep --fixed-strings "."', "x.y\n"),
        ]:
            assert await shell(app, cmd) == expected
        for cmd in [
            "[ ! -f remefs://global/private ]",
            "test ! -e remefs://global/private",
            "od -c remefs://global/private",
        ]:
            await shell(app, f"echo bad > {NOTE}; {cmd}", 2, _allowed_paths=["remefs://project"])
        await shell(app, f"test -e {NOTE}", 1)


async def test_block_output_redirection(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        await shell(app, f"echo old > {NOTE}")
        script = f"""out={NOTE}
last=before
for n in a b c d; do
    if [ "$n" = b ]; then continue; elif [ "$n" = d ]; then break; fi
    echo "$n"
    last=$n
    out={ROOT}/other
done > "$out"
if false; then echo skip; elif true; then echo "$last"; else echo skip; fi >> {NOTE}
echo "$last"
"""
        result = await invoke(app, "shell", cmd=script)
        data = result.metadata["reme_shell"]
        assert result.success and data["stdout"] == "c\n" and data["changed_paths"] == [NOTE], data
        assert await shell(app, f"cat {NOTE}") == "a\nc\nc\n"
        assert await shell(app, f"if false; then echo skip; else echo start; fi>{NOTE}") == ""
        assert await shell(app, f'for n in x y; do echo "$n"; done>>{NOTE}') == ""
        assert await shell(app, f"cat {NOTE}") == "start\nx\ny\n"
        assert await shell(app, f"if false; then echo skip; fi >> {NOTE}; cat {NOTE}") == "start\nx\ny\n"
        assert await shell(app, f"for n in; do echo skip; done > {NOTE}; cat {NOTE}") == ""


async def test_block_output_preserves_files_on_failure(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        await shell(app, f"echo original > {NOTE}")
        for cmd, code in [
            (f"for n in note.txt missing note.txt; do cat {ROOT}/$n; done > {NOTE}", 1),
            (f"if true; then echo partial; cat {ROOT}/missing; fi >> {NOTE}", 1),
            (f"if true; then cat {ROOT}/missing | cat; echo later; fi > {NOTE}", 1),
            (f'if true; then echo "$(cat {ROOT}/missing)"; echo later; fi > {NOTE}', 1),
            (f'if true; then v=$(cat {ROOT}/missing; echo partial); echo "$v"; fi >> {NOTE}', 1),
            (f'for f in $(cat {ROOT}/missing); do echo "$f"; done > {NOTE}', 1),
            (f'echo "$(cat {ROOT}/missing)" > {NOTE}', 1),
            (f"echo bad > $(cat {ROOT}/missing; echo {NOTE})", 1),
            (f"""for n in x; do python -c 'print("partial"); raise SystemExit(7)'; done > {NOTE}""", 7),
        ]:
            result = await invoke(app, "shell", cmd=cmd)
            data = result.metadata["reme_shell"]
            assert data["exit_code"] == code and not data["stdout"] and not data["changed_paths"], data
            assert await shell(app, f"cat {NOTE}") == "original\n"
        cmd = f"if true; then cat {ROOT}/missing 2>/dev/null || echo fallback; fi > {NOTE}"
        assert await shell(app, f"{cmd}; cat {NOTE}") == "fallback\n"
        cmd = f'if true; then echo "$(cat {ROOT}/missing || echo ok)"; fi > {NOTE}'
        assert await shell(app, f"{cmd}; cat {NOTE}") == "ok\n"
        cmd = f'if true; then echo "$(cat {ROOT}/missing)" || echo recovered; fi > {NOTE}'
        assert await shell(app, f"{cmd}; cat {NOTE}") == "recovered\n"
        assert await shell(app, f"if true; then echo ok | grep -c missing; fi > {NOTE}", 1) == ""
        assert await shell(app, f"cat {NOTE}") == "0\n"


async def test_block_output_nested_control_and_pipes(make_app):
    async with make_app() as app:
        script = f"""for n in a b c; do
    if [ "$n" = a ]; then echo first; continue; else echo second; break; fi >> {NOTE}
    echo unreachable
done > {ROOT}/outer
cat {ROOT}/outer {NOTE}"""
        assert await shell(app, script) == "first\nsecond\n"
        cmd = f'v=old; for n in b a; do v=new; echo "$n"; done | sort > {NOTE}; echo "$v"; cat {NOTE}'
        assert await shell(app, cmd) == "old\na\nb\n"
        for control in ("break", "continue"):
            cmd = f'for n in a b; do if true; then {control}; fi | cat; echo "$n"; done > {NOTE}'
            assert await shell(app, f"{cmd}; cat {NOTE}") == "a\nb\n"
        cmd = f'if true; then v=changed; echo "$v"; fi > "{ROOT}/a b"; echo "$v"; cat "{ROOT}/a b"'
        assert await shell(app, cmd) == "changed\nchanged\n"


async def test_block_output_preflight_and_limits(make_app):
    async with make_app(
        components={"file_system": {"default": {"settings": {"limits": {"max_redirect_bytes": 6}}}}}
    ) as app:
        for cmd, error in [
            (
                f"echo bad > {NOTE}; if false; then for n in a; do echo x; done > remefs://global/x; fi",
                "permission_denied",
            ),
            (f"for n in a; do echo bad > {NOTE}; done > $(echo remefs://global/x)", "permission_denied"),
            (f"for n in a b; do echo abc; done > {NOTE}", "limit_exceeded"),
            (f"if true; then echo x; fi > {ROOT}/{{x,y}}", "shell_syntax"),
            (f"for n in a; do echo x; done > {NOTE} | cat", "shell_syntax"),
            (f"if true; then echo x; fi > {NOTE} >> {NOTE}", "shell_syntax"),
            ("for n in a; do echo x; done >", "shell_syntax"),
        ]:
            result = await invoke(app, "shell", cmd=cmd, _allowed_paths=["remefs://project"])
            data = result.metadata["reme_shell"]
            assert data["error"]["code"] == error and not data["changed_paths"], (cmd, data)


async def test_tee_requires_complete_command_substitutions(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        await shell(app, f"echo original > {NOTE}")
        missing = f"cat {ROOT}/missing"
        partial = """python -c 'print("partial"); raise SystemExit(7)'"""
        for cmd, code in [
            (f"""printf '%s' "$({missing})" | tee {NOTE}""", 1),
            (f'echo "$({missing} | cat)" | tee {NOTE}', 1),
            (f'echo replacement | tee "{NOTE}$({missing})"', 1),
            (f"""printf '%s' "$({partial})" | tee {NOTE}""", 7),
            (f'echo "$({partial})" | cat | tee -a {NOTE}', 7),
        ]:
            data = (await invoke(app, "shell", cmd=cmd)).metadata["reme_shell"]
            assert data["exit_code"] == code and not data["changed_paths"], data
            if code == 1:
                assert data["error"]["code"] == "not_found"
            assert await shell(app, f"cat {NOTE}") == "original\n"

        assert await shell(app, f'echo "$({missing})" | cat') == "\n"
        assert await shell(app, f'echo "$({missing} || echo fallback)" | tee {NOTE}') == "fallback\n"
        assert await shell(app, f"cat {NOTE}") == "fallback\n"
        assert await shell(app, f"""printf '%s' "$(true)" | tee {NOTE}""") == ""
        assert await shell(app, f"cat {NOTE}") == ""


async def test_failed_python_never_publishes_incomplete_output(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        await shell(app, f"echo original > {NOTE}")
        for name in ("python", "python3"):
            cmd = shlex.join([name, "-c", 'print("partial"); raise SystemExit(7)'])
            for target in (">", ">>", "| tee", "| cat | tee -a", "| cat >"):
                result = await invoke(app, "shell", cmd=f"{cmd} {target} {NOTE}")
                data = result.metadata["reme_shell"]
                assert data["exit_code"] == 7 and not data["changed_paths"], data
                assert await shell(app, f"cat {NOTE}") == "original\n"
            assert await shell(app, cmd + " | cat") == "partial\n"
        await shell(app, f"echo ok | grep -c absent > {NOTE}", 1)
        assert await shell(app, f"cat {NOTE}") == "0\n"


async def test_head_cannot_hide_a_failure_from_a_writer(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        table = f"{ROOT}/table.txt"
        await shell(app, f"printf 'a 1\\nb\\nc 3\\n' > {table}")
        await shell(app, f"echo original > {NOTE}")
        for producer, code in [
            (f"""python -c 'reme.cat("{ROOT}/missing")' 2>&1""", 1),
            ("""python -c 'print("partial"); raise SystemExit(7)'""", 7),
            (f"echo {table} | xargs awk 'NF != 2 {{exit 2}} {{print}}'", 123),
            (f"cat {table} {ROOT}/missing", 1),
            (f"if true; then echo partial; cat {ROOT}/missing; fi", 1),
        ]:
            for writer in (">", ">>", "| tee", "| tee -a"):
                cmd = f"{producer} | head -n 1 {writer} {NOTE}"
                result = await invoke(app, "shell", cmd=cmd)
                data = result.metadata["reme_shell"]
                assert not result.success and data["exit_code"] == code, (cmd, data)
                assert not data["changed_paths"], cmd
                assert await shell(app, f"cat {NOTE}") == "original\n"

        # A count of zero is complete output even though grep exits with status 1.
        await shell(app, f"grep -c absent {table} | head -n 1 > {NOTE}")
        assert await shell(app, f"cat {NOTE}") == "0\n"


async def test_static_validation_precedes_writes_and_keeps_binary_input(make_app):
    async with make_app(
        components={"file_system": {"default": {"settings": {"python": {"max_code_bytes": 128}}}}}
    ) as app:
        for command in (
            "python3 -c 'print(1)" + " " * 128 + "'",
            "echo \0",
            'python -c "$(echo bad)"',
            'sed -e "$(echo bad)"',
        ):
            result = await invoke(app, "shell", cmd=f"echo bad > {NOTE}; {command}")
            assert not result.success and not result.metadata["reme_shell"]["changed_paths"]
        await shell(app, f"test -f {NOTE}", 1)
        invalid = await invoke(app, "python", code=r'reme.echo("\0")')
        assert not invalid.success and invalid.metadata["reme_python"]["exit_code"] == 2
        result = await invoke(app, "python", code=r'assert reme.od("-c", stdin=b"\0")')
        assert result.success, result.answer


async def test_stderr_redirection_order_and_nested_rpc(make_app):
    async with make_app() as app:
        assert await shell(app, f"cat {NOTE} 2>&1 | head -n 0") == ""
        assert await shell(app, f"cat {NOTE} 2>&1 | grep -c 'not found'") == "1\n"
        assert await shell(app, f"cat {NOTE} 2>/dev/null; echo $?") == "1\n"
        code = "import sys; print('out',flush=True); print('err',file=sys.stderr,flush=True)"
        cmd = shlex.join(["python3", "-c", code])
        assert await shell(app, cmd + " 2>&1 | cat") == "out\nerr\n"
        assert await shell(app, cmd + f" > {NOTE} 2>&1; cat {NOTE}") == "out\nerr\n"
        assert await shell(app, cmd + f" 2>&1 > {NOTE}; cat {NOTE}") == "err\nout\n"
        block = f"if true; then {cmd}; fi"
        assert await shell(app, f"{block} > {NOTE} 2>&1; cat {NOTE}") == "out\nerr\n"
        assert await shell(app, f"{block} 2>&1 > {NOTE}; cat {NOTE}") == "err\nout\n"
        assert await shell(app, f"for i in x; do {cmd}; done 2>/dev/null | cat") == "out\n"
        cmd = shlex.join(["python", "-c", "reme.cat('remefs://project/gone')"])
        assert await shell(app, cmd + " 2>&1", 1) == "not found: remefs://project/gone\n"
        assert await shell(app, cmd + " 2>/dev/null", 1) == ""
        for bad in ["2>&2", "2>&10", "2>&1 2>/dev/null", "2>remefs://project/x"]:
            await shell(app, "echo bad " + bad, 2)


async def test_python_merged_output_keeps_descriptor_write_order(make_app, storage):
    code = r"""
import os, sys
for _ in range(32):
    os.write(2, b"first\n")
    print("second", flush=True)
    print("third", file=sys.stderr, flush=True)
    os.write(1, b"last\n")
"""
    cmd = shlex.join(["python", "-c", code])
    expected = "first\nsecond\nthird\nlast\n" * 32
    async with make_app(components=storage_components(storage)) as app:
        assert await shell(app, f"{cmd} 2>&1 | cat") == expected
        assert await shell(app, f"{cmd} 2>&1 | head -n 1 > {NOTE}; cat {NOTE}") == "first\n"
        assert await shell(app, f"if true; then {cmd}; fi > {NOTE} 2>&1; cat {NOTE}") == expected
        assert await shell(app, f"{cmd} 2>&1 > {NOTE}") == "first\nthird\n" * 32
        assert await shell(app, f"cat {NOTE}") == "second\nlast\n" * 32


async def test_od_bytes_and_duplicate_rows(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        assert await shell(app, "od -c") == "0000000\n"
        assert await shell(app, "printf 'A\\nB\\t' | od -c -") == "0000000   A  \\n   B  \\t\n0000004\n"
        await shell(app, f"echo AAHz/w== | base64 -d > {NOTE}")
        assert await shell(app, f"od -c < {NOTE}") == "0000000  \\0 001 363 377\n0000004\n"
        row = "   x" * 16
        await shell(app, f"echo -n {'x'*12} > {NOTE}")
        assert await shell(app, "od -c " + " ".join([NOTE] * 4)) == f"0000000{row}\n*\n0000060\n"
        assert await shell(app, "od -vc " + " ".join([NOTE] * 4)) == (
            f"0000000{row}\n0000020{row}\n0000040{row}\n0000060\n"
        )
        await shell(app, "od -x", 2)


async def test_basic_sed_and_extended_patterns(make_app):
    async with make_app() as app:
        for expr in (r"sed 's/^\([a-z]*\):\([0-9]*\)$/\2 \1/'", r"sed -E 's/^([a-z]*):([0-9]*)$/\2 \1/'"):
            assert await shell(app, "echo east:10 | " + expr) == "10 east\n"
        assert await shell(app, r"echo 'x(y)' | sed 's/(y)/[1]/'") == "x[1]\n"
        assert await shell(app, r"echo 'x(y)' | sed 's#\([a-z]\)(y)#\1/(ok)#'") == "x/(ok)\n"
        assert await shell(app, r"echo 'AB' | sed -n '/\(A\|C\)B/p'") == "AB\n"


async def test_jq_interpolation_and_variable_binding(make_app):
    async with make_app() as app:
        rows = """cat <<'EOF' | jq -sr """
        data = '\n{"zone":"west","amount":3}\n{"zone":"east","amount":5}\n{"zone":"west","amount":4}\nEOF'
        query = r""" 'group_by(.zone) | map({zone: .[0].zone, sum: (map(.amount) | add)}) |
              sort_by(.zone) | .[] | "\(.zone)=\(.sum)"' """
        assert await shell(app, rows + query + data) == "east=5\nwest=7\n"
        query = r""" 'map(.zone) | unique | .[] as $z | "\($z)=\(. | length)"' """
        assert await shell(app, rows + query + data) == "east=2\nwest=2\n"
        query = r""" '(map(.zone) | unique | .[]) as $z | "\($z)=\([.[] | select(.zone == $z) | .amount] | add)"' """
        assert await shell(app, rows + query + data) == "east=5\nwest=7\n"
        assert (
            await shell(app, r"""jq -nr '"hello|as $x \\(.not_code) \("hi")"' """) == "hello|as $x \\(.not_code) hi\n"
        )
        assert await shell(app, """jq -n '2 as $n | ($n+1) as $m | $m+$n'""") == "5\n"
        assert await shell(app, """jq -ne 'false as $n | $n'""", 1) == "false\n"
        assert await shell(app, """jq -ne 'empty as $n | $n'""", 4) == ""
        assert await shell(app, r"""jq -nr --arg v 'a" | empty' '$v as $s | "\($s)"'""") == 'a" | empty\n'
        for query in [r'"\(.x"', "2 as $z | $missing", "1 as $n |", "1 as $n | badfunc", "1 as $n | . |"]:
            await shell(app, f"echo bad > {NOTE}; jq -n '{query}'", 2)
            await shell(app, f"test -e {NOTE}", 1)


async def test_mv_update_options(make_app):
    async with make_app() as app:
        folder = f"{ROOT}/dest"
        target = f"{folder}/note.txt"
        await shell(app, f"mkdir {folder}; echo new > {NOTE}; echo old > {target}")
        for flags in ("-fn", "--force --no-clobber", "--update=none"):
            result = await invoke(app, "shell", cmd=f"mv {flags} {NOTE} {folder}")
            assert result.success and not result.metadata["reme_shell"]["changed_paths"]
        result = await invoke(app, "shell", cmd=f"mv --update=none-fail {NOTE} {folder}")
        data = result.metadata["reme_shell"]
        assert data["error"]["code"] == "already_exists" and target in data["stderr"]
        assert not data["changed_paths"]
        await shell(app, f"echo bad > {NOTE}; mv --update=invalid {NOTE} {folder}", 2)
        assert await shell(app, f"cat {NOTE} {target}") == "new\nold\n"
        await shell(app, f"mv -nf {NOTE} {folder}")
        assert await shell(app, f"cat {target}") == "new\n"
        await shell(app, f"mv -n {target} {NOTE}")
        assert await shell(app, f"cat {NOTE}") == "new\n"
        assert "--update=none-fail" in await shell(app, "mv --help")


async def test_mv_no_clobber_continues_after_duplicate_names(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        for i, (flags, code) in enumerate((("-n", 0), ("--update=none", 0), ("--update=none-fail", 1))):
            src, dest = f"{ROOT}/src{i}", f"{ROOT}/dest{i}"
            await shell(app, f"mkdir {src} {dest}; echo first > {NOTE}; echo second > {src}/note.txt; touch {src}/next")
            result = await invoke(app, "shell", cmd=f"mv {flags} {NOTE} {src}/note.txt {src}/next {dest}")
            data = result.metadata["reme_shell"]
            assert data["exit_code"] == code
            assert bool(data["stderr"]) == bool(code)
            assert await shell(app, f"cat {dest}/note.txt {src}/note.txt") == "first\nsecond\n"
            await shell(app, f"test -e {dest}/next")


@pytest.mark.parametrize("command", ["cp", "mv"])
async def test_replace_regular_files_by_default(make_app, storage, command):
    async with make_app(components=storage_components(storage)) as app:
        folder = f"{ROOT}/dest"
        other = f"{ROOT}/other"
        await shell(app, f"mkdir {folder}")
        for dest, target in [(other, other), (folder, f"{folder}/note.txt")]:
            await shell(app, f"echo new > {NOTE}; echo old > {target}")
            await shell(app, f"{command} {NOTE} {dest}")
            assert await shell(app, f"cat {target}") == "new\n"
            if command == "cp":
                assert await shell(app, f"cat {NOTE}") == "new\n"
            else:
                await shell(app, f"test -e {NOTE}", 1)
            await shell(app, f"{command} {target} {target}", 2)
            assert await shell(app, f"cat {target}") == "new\n"

        # Two inputs with the same name must not clobber each other in a single command.
        await shell(app, f"mkdir {ROOT}/src; echo first > {NOTE}; echo second > {ROOT}/src/note.txt")
        await shell(app, f"{command} {NOTE} {ROOT}/src/note.txt {folder}", 2)
        assert await shell(app, f"cat {folder}/note.txt {ROOT}/src/note.txt") == "first\nsecond\n"


@pytest.mark.parametrize(
    "command",
    [
        f"cp {ROOT}/src/note.md {ROOT}/out/src/note.md",
        f"cp {ROOT}/src/note.md {ROOT}/out/src",
        f"cp -r {ROOT}/src {ROOT}/out",
        f"mv {ROOT}/src/note.md {ROOT}/out/src/note.md",
        f"mv {ROOT}/src/note.md {ROOT}/out/src",
    ],
)
async def test_reject_hard_links_but_allow_identical_files(make_app, tmp_path, command):
    async with make_app() as app:
        await shell(app, f"mkdir -p {ROOT}/src {ROOT}/out/src; echo note > {ROOT}/src/note.md")
        root = tmp_path / "workspace/project"
        source = root / "src/note.md"
        target = root / "out/src/note.md"
        target.hardlink_to(source)
        before = source.stat()
        result = await invoke(app, "shell", cmd=command)
        data = result.metadata["reme_shell"]
        assert data["exit_code"] != 0 and data["error"]["code"] == "same_file", data
        assert not data["changed_paths"]
        assert source.samefile(target) and os.path.samestat(before, target.stat())
        assert target.stat().st_nlink == 2 and target.read_bytes() == b"note\n"

        target.unlink()
        target.write_bytes(source.read_bytes())
        await shell(app, command)
        assert target.read_bytes() == b"note\n"
        if command.startswith("mv"):
            assert not source.exists()
        else:
            assert not source.samefile(target) and source.read_bytes() == b"note\n"


def can_open_for_writing(path):
    # A privileged user can still open a 0444 file for writing.
    try:
        fd = os.open(path, os.O_WRONLY)
    except PermissionError:
        return False
    os.close(fd)
    return True


@pytest.mark.parametrize(
    "operator",
    [">", ">>", "| tee", "| tee -a", "| tee --append"],
)
async def test_shell_output_requires_writable_destination(make_app, tmp_path, operator):
    async with make_app() as app:
        target = tmp_path / "workspace/project/note.txt"
        for mode in (0o444, 0o600):
            target.write_bytes(b"approved\n")
            target.chmod(mode)
            try:
                writable = can_open_for_writing(target)
                before = target.stat().st_mode
                result = await invoke(app, "shell", cmd=f"echo draft {operator} {NOTE}")
                data = result.metadata["reme_shell"]
                assert result.success == writable, data
                if writable:
                    append = operator in (">>", "| tee -a", "| tee --append")
                    assert target.read_bytes() == (b"approved\ndraft\n" if append else b"draft\n")
                    assert data["changed_paths"] == [NOTE]
                else:
                    assert data["error"]["code"] == "permission_denied" and not data["changed_paths"]
                    assert target.read_bytes() == b"approved\n" and target.stat().st_mode == before
            finally:
                target.chmod(0o600)


@pytest.mark.parametrize(
    "command",
    [
        f"cp {ROOT}/src/note.md {ROOT}/out/src/note.md",
        f"cp {ROOT}/src/note.md {ROOT}/out/src",
        f"cp -r {ROOT}/src {ROOT}/out",
    ],
)
async def test_cp_requires_writable_destination(make_app, tmp_path, command):
    async with make_app() as app:
        await shell(app, f"mkdir -p {ROOT}/src {ROOT}/out/src; echo draft > {ROOT}/src/note.md")
        target = tmp_path / "workspace/project/out/src/note.md"
        target.write_bytes(b"approved")
        target.chmod(0o444)
        try:
            writable = can_open_for_writing(target)
            mode = target.stat().st_mode
            result = await invoke(app, "shell", cmd=command)
            data = result.metadata["reme_shell"]
            assert result.success == writable, data
            if writable:
                assert target.read_bytes() == b"draft\n"
            else:
                assert data["error"]["code"] == "permission_denied" and not data["changed_paths"]
                assert target.read_bytes() == b"approved" and target.stat().st_mode == mode
            assert await shell(app, f"cat {ROOT}/src/note.md") == "draft\n"
        finally:
            target.chmod(0o600)
        await shell(app, command)
        assert target.read_bytes() == b"draft\n"


@pytest.mark.parametrize("command", ["cp", "mv"])
async def test_trailing_slash_requires_directory(make_app, storage, command):
    async with make_app(components=storage_components(storage)) as app:
        saved, missing, folder = f"{ROOT}/saved", f"{ROOT}/missing", f"{ROOT}/folder"
        await shell(app, f"echo draft > {NOTE}; echo approved > {saved}; mkdir {folder}")
        for args in (f"{NOTE} {saved}/", f"{NOTE}/ {saved}", f"{NOTE} {missing}/", f"{NOTE}/ {folder}/"):
            result = await invoke(app, "shell", cmd=f"{command} {args}")
            data = result.metadata["reme_shell"]
            assert data["exit_code"] != 0 and data["error"]["code"] == "not_directory", data
            assert not data["changed_paths"]
            assert await shell(app, f"cat {NOTE} {saved}") == "draft\napproved\n"
            await shell(app, f"test -e {missing}", 1)
            await shell(app, f"test -e {folder}/note.txt", 1)

        await shell(app, f"{command} {NOTE} {folder}/")
        assert await shell(app, f"cat {folder}/note.txt") == "draft\n"
        directory_command = "cp -r" if command == "cp" else "mv"
        await shell(app, f"{directory_command} {folder}/ {missing}/")
        assert await shell(app, f"cat {missing}/note.txt") == "draft\n"


async def test_trailing_slash_protects_file_operands_and_redirects(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        missing, folder = f"{ROOT}/missing", f"{ROOT}/folder"
        await shell(app, f"echo original > {NOTE}")
        for command in (
            "rm",
            "rm -rf",
            "touch",
            "cat",
            "cat <",
            "sed -i s/original/new/",
            "echo new >",
            "echo new >>",
            "echo new | tee",
            "echo new | tee -a",
        ):
            result = await invoke(app, "shell", cmd=f"{command} {NOTE}/")
            data = result.metadata["reme_shell"]
            assert data["exit_code"] != 0 and not data["changed_paths"], (command, data)
            assert await shell(app, f"cat {NOTE}") == "original\n"
        for command in ("touch", "echo new >", "echo new >>", "echo new | tee", "echo new | tee -a"):
            result = await invoke(app, "shell", cmd=f"{command} {missing}/")
            data = result.metadata["reme_shell"]
            assert data["exit_code"] != 0 and not data["changed_paths"], (command, data)
            await shell(app, f"test -e {missing}", 1)

        await shell(app, f"rm -f {missing}/")
        await shell(app, f"touch -c {missing}/")
        await shell(app, f"test -e {missing}", 1)
        await shell(app, f"mkdir {folder}/; test -d {folder}/")
        await shell(app, f"test -e {NOTE}/", 1)
        await shell(app, f"[ ! -f {NOTE}/ ]")
        assert await shell(app, f"basename {NOTE}/") == "note.txt\n"
        await shell(app, f"rmdir {folder}/")


@pytest.mark.parametrize("command", ["cp -r", "mv"])
async def test_preserve_both_paths_on_type_conflict(make_app, storage, command):
    async with make_app(components=storage_components(storage)) as app:
        folder = f"{ROOT}/dest"
        child = f"{folder}/note.txt/child"
        await shell(app, f"mkdir -p {folder}/note.txt; echo child > {child}; echo saved > {NOTE}")
        for args, error in [(f"{folder} {NOTE}", "not_directory"), (f"{NOTE} {folder}", "is_directory")]:
            result = await invoke(app, "shell", cmd=f"{command} {args}")
            data = result.metadata["reme_shell"]
            assert data["exit_code"] != 0 and data["error"]["code"] == error, data
            assert not data["changed_paths"]
            assert await shell(app, f"cat {NOTE} {child}") == "saved\nchild\n"


async def test_recursive_copy_replaces_files_and_preserves_other_children(make_app, storage):
    async with make_app(components=storage_components(storage)) as app:
        src, dest = f"{ROOT}/src", f"{ROOT}/dest"
        await shell(app, f"mkdir -p {src} {dest}/src; echo new > {src}/a")
        await shell(app, f"echo old > {dest}/src/a; echo keep > {dest}/src/b")
        await shell(app, f"cp -r {src} {dest}")
        assert await shell(app, f"cat {src}/a {dest}/src/a {dest}/src/b") == "new\nnew\nkeep\n"
        await shell(app, f"mv {src} {dest}", 1)
        assert await shell(app, f"cat {src}/a {dest}/src/b") == "new\nkeep\n"


async def test_whole_lines_no_filename_and_visible_bytes(make_app):
    async with make_app() as app:
        await shell(app, rf"printf 'TODO trace 42\nTODO trace 421\nA.B\nAxB\n' > {NOTE}")
        other = ROOT + "/second.txt"
        await shell(app, f"cp {NOTE} {other}")
        for command in ("rg -I", "grep -h", "rg --no-filename", "grep --no-filename"):
            assert await shell(app, f"{command} -cx 'TODO trace 42' {NOTE} {other}") == "1\n1\n"
            assert await shell(app, f"{command} --line-regexp -F 'A.B' {NOTE} {other}") == "A.B\nA.B\n"
        assert await shell(app, "echo 'x x' | grep -o x") == "x\nx\n"
        assert await shell(app, "echo 'x x' | grep -co x") == "1\n"
        assert await shell(app, "echo y | grep -vo x") == ""
        assert await shell(app, f"grep -Fx 'TODO trace 42' {NOTE}") == "TODO trace 42\n"
        assert await shell(app, r"printf 'A\tB\r\nC' | cat -A") == "A^IB^M$\nC"
        assert await shell(app, "echo AAHz/w== | base64 -d | cat -A") == "^@^AM-sM-^?"
        assert await shell(app, r"printf 'A\nB\n' | cat -An | cut -f 2") == "A$\nB$\n"


async def test_python_binds_values_as_data_and_reads_raw_bytes(make_app):
    code = r"""
assert reme.od("-c", stdin=b"\x00\xff\n") == "0000000  \\0 377  \\n\n0000003\n"
assert reme.cat("-A", stdin=b"\t\r\n")=="^I^M$\n"
assert reme.jq("-r",r'.id as $id | "\($id)=\(.status)"',stdin='{"id":2,"status":"ok"}')=="2=ok\n"
assert reme.sed(r"s/\([a-z]*\):\([0-9]*\)/\2 \1/",stdin="east:10\n")=="10 east\n"
assert reme.grep("-Fx", "A.B", stdin="A.B\nAxB\n")=="A.B\n"
assert reme.rg("--fixed-strings", "A.B", stdin="A.B\nAxB\n")=="A.B\n"
"""
    async with make_app() as app:
        result = await invoke(app, "python", code=code)
        assert result.success, result.answer


@pytest.mark.parametrize("storage_workspace", ["local", "sftp"], indirect=True)
async def test_note_edits_require_writable_destination(storage_workspace):
    start, project = storage_workspace
    uri = f"{ROOT}/note.md"
    async with start() as app:
        target = project / "note.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"approved\n")
        target.chmod(0o444)
        try:
            if can_open_for_writing(target):
                pytest.skip("current account can write files with mode 0444")
            patch = f"*** Begin Patch\n*** Update File: {uri}\n@@\n-approved\n+draft\n*** End Patch"
            for job, arguments in (
                ("apply_patch", dict(patch=patch)),
                ("update_frontmatter", dict(path=uri, key="title", value="draft")),
            ):
                result = await invoke(app, job, **arguments)
                assert not result.success and result.metadata["file_system"]["error"]["code"] == "permission_denied"
                assert target.read_bytes() == b"approved\n"
        finally:
            target.chmod(0o600)
