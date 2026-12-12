"""Compound shell programs operate only on scoped files, including in nested commands."""

import os

import pytest

from reme.components.file_system import CallScope

pytestmark = pytest.mark.asyncio
ROOT = "remefs://project"


async def test_filtered_log_loop_streams_into_tail(tmp_path, run):
    for index, content in enumerate(("POST /restart_service\nfirst", "GET /", "POST /restart_service\nlast")):
        folder = tmp_path / f"project/pytest-{index}/run"
        folder.mkdir(parents=True)
        (folder / "service.log").write_text(content + "\n", newline="\n")
    cmd = (
        f"for p in {ROOT}/pytest-*/run/service.log; do\n"
        '  if rg -q "POST /restart_service" "$p"; then\n'
        '    tail -20 "$p" | cut -c1-300\n'
        "  fi\n"
        "done | tail -3"
    )
    assert (await run(cmd)).stdout == "first\nPOST /restart_service\nlast\n"
    assert (await run(cmd.replace("POST /restart_service", "missing"))).stdout == ""
    prefixed = f"d={ROOT}; " + cmd.replace(ROOT, '"$d"')
    assert (await run(prefixed)).stdout == "first\nPOST /restart_service\nlast\n"


async def test_substitution_selects_latest_directory_and_preserves_literal_data(tmp_path, run):
    for index in (1, 2):
        folder = tmp_path / f"project/pytest-{index}/run"
        folder.mkdir(parents=True)
        (folder / "service.log").write_text(f"{index}\n", newline="\n")
        os.utime(folder, (1000 * index, 1000 * index))
    cmd = f'd=$(ls -td {ROOT}/pytest-[0-9]*/run | head -1); tail -16 "$d/service.log"'
    assert (await run(cmd)).stdout == "2\n"
    assert (await run("echo $d", status=2)).error["code"] == "shell_syntax"
    cmd = """x=before; y=$(x=after; printf '%s\\n\\n' 'a $x ; *  '); echo "$x:$(echo "$y")!" """
    assert (await run(cmd)).stdout == "before:a $x ; *  !\n"
    assert (await run("x=$(test -z value) || echo failed")).stdout == "failed\n"


async def test_substitution_runs_once_only_in_selected_branches(tmp_path, run):
    cmd = (
        f"if test -e {ROOT}/missing; then echo $(touch {ROOT}/skipped); "
        f"elif test -d {ROOT}; then echo $(echo one >> {ROOT}/count; echo ok); "
        f"else touch {ROOT}/skipped; fi | cat"
    )
    result = await run(cmd)
    assert result.stdout == "ok\n" and len(result.changed_paths) == 1
    assert (tmp_path / "project/count").read_text() == "one\n"
    assert not (tmp_path / "project/skipped").exists()
    assert (await run("if test -z x; then echo no; else echo yes; fi")).stdout == "yes\n"
    assert (await run("if test -z x; then echo no; fi")).stdout == ""


async def test_loop_control_and_pipe_scope(tmp_path, run):
    cmd = (
        "v=outer; for p in a b c d; do "
        'if test "$p" = b; then continue; elif test "$p" = d; then break; fi; '
        'v=$p; echo "$v"; done | cat; echo "$v"'
    )
    assert (await run(cmd)).stdout == "a\nc\nouter\n"
    result = await run(f"for p in a b; do echo $p | cat; touch {ROOT}/later; done | head -1")
    assert result.stdout == "a\n" and any(stage["early_closed"] for stage in result.stages)
    assert not (tmp_path / "project/later").exists()


@pytest.mark.parametrize("delimiter", ["'PY'", '"PY"'])
async def test_quoted_document_is_literal_and_next_command_runs(tmp_path, run, delimiter):
    body = "# 中文\nprint('$HOME')\n$(unknown) | < & > `literal`\n\nPY extra\n"
    result = await run(f"cat >{ROOT}/smoke.py <<{delimiter}\n{body}PY\ncat {ROOT}/smoke.py")
    assert result.stdout == body
    assert (tmp_path / "project/smoke.py").read_bytes() == body.encode()
    assert len(result.changed_paths) == 1


async def test_document_expansion_empty_stdin_and_write_limit(tmp_path, filesystem, run):
    cmd = "v=abc; cat <<END | tail -2\n'$v'\n$(echo ok) \\$HOME\nEND"
    assert (await run(cmd)).stdout == "'abc'\nok $HOME\n"
    (tmp_path / "project/existing").write_text("match\n", newline="\n")
    empty = await run("rg match <<'END'\nEND\n", status=1)
    assert empty.stdout == empty.stderr == ""
    filesystem.limits.max_redirect_bytes = 3
    result = await run(f"cat >{ROOT}/existing <<'DOC'\nlong\nDOC\n", status=2)
    assert result.error["code"] == "limit_exceeded"
    assert (tmp_path / "project/existing").read_text() == "match\n"


async def test_stderr_sink_is_local_and_preserves_status_and_errors(tmp_path, run):
    empty = f"rg missing {ROOT}"
    warning = (await run(empty, status=1)).stderr
    assert warning
    assert (await run(f"{empty} 2> /dev/null", status=1)).stderr == ""
    assert (await run(f"{empty} 2>/dev/null | {empty}", status=1)).stderr == warning
    assert (await run(f"{empty} | {empty} 2>/dev/null", status=1)).stderr == warning
    assert (await run(f"{empty} 2>/dev/null; {empty}", status=1)).stderr == warning
    result = await run(f"ls {ROOT}/absent 2>/dev/null", status=2)
    assert result.stderr == "" and result.error["code"] == "not_found"
    result = await run(f"cat {ROOT}/absent 2>/dev/null || echo fallback")
    assert result.stdout == "fallback\n" and not result.error
    assert result.stages[0]["error"]["code"] == "not_found"
    assert not list((tmp_path / "project").iterdir())


async def test_hidden_names_require_explicit_dot_per_path_component(tmp_path, run):
    for directory in (".cache", "visible"):
        hidden = tmp_path / "project" / directory / ".tmp1"
        hidden.mkdir(parents=True)
        (hidden / ".entry").write_text("data")
    result = await run(f"du -ab {ROOT}/*/.tmp* 2>/dev/null | head -8")
    assert "visible/.tmp1/.entry" in result.stdout and ".cache" not in result.stdout
    assert not any(stage.get("error") for stage in result.stages)
    assert (await run(f"ls -d {ROOT}/.ca*/.tmp*")).stdout == f"{ROOT}/.cache/.tmp1\n"


@pytest.mark.parametrize(
    "invalid",
    [
        "if test -n ok; then echo yes; else cat remefs://outside/secret; fi",
        "if echo ok; then echo yes; fi | curl",
        "if echo ok; then echo yes",
        "if echo ok; then break; fi",
        "x=$(cat remefs://outside/secret)",
        "x=$(echo $(curl))",
        "x=$(echo ok",
        "x=echo; $x hi",
        "x=-n; echo $x",
        'x=$(echo hi); python -c "$x"',
        "cat <<END\n$(unknown)\nEND",
        "cat <<'END'\nmissing terminator\n",
        "cat <<END < remefs://project/a\nEND\n",
        "cat remefs://outside/secret 2>/dev/null",
        "echo ok 2>remefs://project/dev/null",
        "echo ok 2>&1",
        "echo ok 2>/dev/null 2>/dev/null",
        "echo ok 3>/dev/null",
        "echo ok >/dev/null",
    ],
)
async def test_static_errors_reject_entire_program_before_writes(tmp_path, run, invalid):
    result = await run(f"touch {ROOT}/before; {invalid}", status=2)
    assert result.error and result.stderr
    assert not (tmp_path / "project/before").exists()


async def test_dynamic_paths_and_command_permissions_are_rechecked(tmp_path, run):
    for cmd in (
        'p=$(echo remefs://outside/file); cat "$p" 2>/dev/null',
        'p=$(echo remefs://outside/file); echo no >"$p"',
        "if test -z x; then cat remefs://project/file; fi",
    ):
        limited = CallScope.from_config(read_paths=[ROOT], write_paths=[ROOT], commands=["test", "echo", "cat"])
        if cmd.startswith("if"):
            limited = CallScope(commands=["test"])
        result = await run(cmd, status=2, allowed=limited)
        assert result.error["code"] == "permission_denied" and result.stderr
    assert (await run("x=$(echo -- -n); echo -- $x")).stdout == "-n\n"
    assert (await run("echo $(echo -- -n)", status=2)).error["code"] == "shell_syntax"
    assert not (tmp_path / "outside").exists()


async def test_nested_programs_share_budgets_and_never_truncate_substitutions(filesystem, run):
    filesystem.limits.max_loop_depth = 1
    assert (await run("echo $(echo $(echo bad))", status=2)).error["code"] == "shell_syntax"
    filesystem.limits.max_output_bytes = 3
    result = await run("echo $(echo abc)", status=2)
    assert result.error["code"] == "limit_exceeded" and not result.stdout
    filesystem.limits.max_commands = 2
    result = await run("x=$(echo a); echo ok", status=2)
    assert result.error["code"] == "limit_exceeded"


async def test_redirect_failure_cannot_report_a_successful_write(tmp_path, run):
    target = tmp_path / "project/result"
    target.write_text("old")
    cmd = f"cat {ROOT}/missing 2>/dev/null | cat >{ROOT}/result"
    result = await run(cmd + " && echo published", status=2)
    assert result.error["code"] == "not_found"
    assert result.stderr == result.stdout == "" and not result.changed_paths
    assert (await run(cmd + " || echo fallback")).stdout == "fallback\n"
    assert target.read_text() == "old"


@pytest.mark.parametrize("target", ["echo", "-I{} echo {}"])
async def test_xargs_cannot_turn_input_into_an_option(run, target):
    result = await run(f"echo -- -n | xargs {target}", status=2)
    assert result.error["code"] == "shell_syntax"
    literal = target.replace("echo", "echo --")
    assert (await run(f"echo -- -n | xargs {literal}")).stdout == "-n\n"


async def test_unauthorized_static_prefix_blocks_nested_side_effects(tmp_path, run):
    cmd = f"cat remefs://outside/$(touch {ROOT}/marker; echo file)"
    result = await run(cmd, status=2)
    assert result.error["code"] == "permission_denied"
    assert not result.changed_paths and not (tmp_path / "project/marker").exists()


async def test_missing_file_allows_explicit_recovery_but_keeps_diagnostics(run):
    cmd = f"cat {ROOT}/missing"
    for program in (cmd + " || echo next", cmd + "; echo next", f"if {cmd}; then echo wrong; else echo next; fi"):
        result = await run(program)
        assert result.stdout == "next\n" and "missing" in result.stderr
        assert result.error is None and result.stages[0]["error"]["code"] == "not_found"
    failure = await run(cmd + " && echo wrong", status=2)
    assert failure.error["code"] == "not_found" and not failure.stdout
    denied = await run("cat remefs://private/file || echo wrong", status=2)
    assert denied.error["code"] == "permission_denied" and not denied.stdout


@pytest.mark.parametrize("redirect", ["", "2>/dev/null"])
async def test_read_pipeline_keeps_last_status_and_upstream_diagnostics(tmp_path, run, redirect):
    (tmp_path / "project/input").write_text("line\n", newline="\n")
    result = await run(f"cat {ROOT}/input {ROOT}/missing {redirect} | wc -l && echo done")
    assert result.stdout == "1\ndone\n"
    assert bool(result.stderr) == (not redirect)
    assert result.stages[0]["error"]["code"] == "not_found"
    assert [stage["exit_code"] for stage in result.stages] == [2, 0, 0]


@pytest.mark.parametrize("redirect", ["", "2>/dev/null"])
async def test_lookup_failure_does_not_publish_partial_input(tmp_path, run, redirect):
    (tmp_path / "project/input").write_text("partial\n", newline="\n")
    (tmp_path / "project/output").write_text("original\n", newline="\n")
    cmd = f"cat {ROOT}/input {ROOT}/missing {redirect} | tee {ROOT}/output | cat >{ROOT}/copy || echo failed"
    result = await run(cmd)
    assert result.stdout == "failed\n" and not result.changed_paths
    assert bool(result.stderr) == (not redirect)
    assert (tmp_path / "project/output").read_text() == "original\n"
    assert not (tmp_path / "project/copy").exists()
