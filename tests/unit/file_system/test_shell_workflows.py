"""End-to-end shell workflows with real streaming commands and isolated files."""

import asyncio
import codecs
import os

import pytest

from reme.components.file_system import CallScope

pytestmark = pytest.mark.asyncio
ROOT = "remefs://project"


async def test_directory_search_filters_and_binary_detection(tmp_path, run):
    project = tmp_path / "project"
    for name in ["a.py", "test_keep.py", "test_drop.py", "README", "a.md", "b.yaml", ".config"]:
        (project / name).write_text("TODO\n", newline="\n")
    (project / "binary").write_bytes(b"TODO\x00\xff")
    (project / "utf16").write_bytes(codecs.BOM_UTF16_LE + "TODO".encode("utf-16-le"))
    assert len((await run(f"rg --files {ROOT}")).stdout.splitlines()) == 8
    assert len((await run(f"rg --files --hidden {ROOT}")).stdout.splitlines()) == 9
    for tool in ("rg --no-heading --files-with-matches", "grep -rl"):
        lines = (await run(f"{tool} TODO {ROOT}")).stdout.splitlines()
        assert len(lines) == 7 and f"{ROOT}/utf16" in lines and f"{ROOT}/binary" not in lines
    assert (await run(f"rg --files -g '!*.py' {ROOT} | wc -l")).stdout == "5\n"
    globs = "--glob='*.{py,md}' -g '!test_*' --glob test_keep.py"
    assert (await run(f"rg --files {globs} {ROOT} | sort")).stdout.splitlines() == [
        f"{ROOT}/a.md",
        f"{ROOT}/a.py",
        f"{ROOT}/test_keep.py",
    ]
    assert not (await run(f"rg no_match {ROOT}", status=1)).stderr
    assert "No searchable" in (await run(f"rg -g '*.missing' TODO {ROOT}", status=1)).stderr


async def test_piped_search_uses_input_even_when_empty_and_never_poisons_shared_plans(tmp_path, run):
    (tmp_path / "project/a.md").write_text("TODO repo\n", newline="\n")
    (tmp_path / "project/b.txt").write_text("TODO file\n", newline="\n")
    result = await run("echo 'TODO pipe' | rg TODO; rg TODO | sort")
    assert result.stdout.splitlines() == ["TODO pipe", f"{ROOT}/a.md:TODO repo", f"{ROOT}/b.txt:TODO file"]
    assert (await run(f"rg TODO < {ROOT}/b.txt")).stdout == "TODO file\n"
    assert (await run(f"echo 'TODO pipe' | rg TODO {ROOT}/a.md")).stdout == "TODO repo\n"
    empty = await run("printf '' | rg TODO", status=1)
    assert empty.stdout == empty.stderr == ""


async def test_early_pipeline_exit_closes_directory_and_file_iterators(tmp_path, run):
    for i in range(8):
        directory = tmp_path / f"project/lib/{i}"
        directory.mkdir(parents=True)
        (directory / "base.py").write_text("class Job\n" * 500, newline="\n")
    errors = []
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _, event: errors.append(event))
    try:
        for _ in range(3):
            result = await run(f"rg --files {ROOT} | rg base.py | head -1")
            assert result.stdout.endswith("/base.py\n")
            assert (await run(f"rg Job {ROOT} | head -1")).stdout.endswith(":class Job\n")
            assert (await run(f"rg --files {ROOT} | echo done")).stdout == "done\n"
            await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)
    assert not errors


async def test_braces_only_expand_at_unquoted_path_positions(tmp_path, run):
    for name in ("service", "job/base", "job/stream", "{service,job}"):
        folder = tmp_path / "project" / name
        folder.mkdir(parents=True)
        (folder / "a.py").write_text("aaa\n", newline="\n")
    result = await run(f"rg --files {ROOT}/{{service,job/{{base,stream}}}} | sort | xargs wc -l")
    assert result.stdout.splitlines()[-1] == "3 total"
    assert (await run(f"cat '{ROOT}/{{service,job}}/a.py'")).stdout == "aaa\n"
    assert (await run(f"rg 'a{{1,3}}' {ROOT}/service/a.py")).stdout == "aaa\n"
    assert (await run("echo a{1,3}")).stdout == "a{1,3}\n"


@pytest.mark.parametrize(
    "bad",
    [
        "cat remefs://project/{good,../escape}",
        "cat remefs://{project,private}/file",
        "cat remefs://project/" + "{a,b}" * 12,
        "find remefs://project -name a -o",
        "find remefs://project !",
        "cut -c1 -f2",
        "cut -c2-1",
        "sort -nh",
        "grep -EF hello",
        "xargs -I{} {} arg",
        "xargs -I{} unknown {}",
    ],
)
async def test_invalid_static_arguments_do_not_publish_earlier_writes(tmp_path, run, bad):
    await run(f"touch {ROOT}/marker; {bad}", status=2)
    assert not (tmp_path / "project/marker").exists()


async def test_find_keeps_predicate_order_and_excludes_negated_files(tmp_path, run):
    for name in ("a.YAML", "b.json", "d.pyc"):
        (tmp_path / "project" / name).touch()
    os.utime(tmp_path / "project/b.json", (10, 10))
    result = await run(f"find {ROOT} -iname '*.yaml' -o -name '*.json' | sort")
    assert result.stdout.splitlines() == [f"{ROOT}/a.YAML", f"{ROOT}/b.json"]
    assert (await run(f"find {ROOT} -type f ! -name '*.pyc' -mmin +720")).stdout == f"{ROOT}/b.json\n"


async def test_latest_directory_to_xargs_and_line_preservation(tmp_path, run):
    for stamp, name in enumerate(("older", "newer"), 1):
        folder = tmp_path / "project" / name
        folder.mkdir()
        (folder / "service.log").write_text("first\n" + name + "\n", newline="\n")
        os.utime(folder, (stamp, stamp))
    (tmp_path / "project/not_a_directory").touch()
    assert (await run(f"ls -td {ROOT}/*/ | head -1 | xargs -I{{}} tail -1 {{}}/service.log")).stdout == "newer\n"
    assert (await run(f"ls -1p {ROOT}")).stdout.splitlines() == ["newer/", "not_a_directory", "older/"]
    assert (await run("printf 'a b\\nc d\\n' | xargs -I{} echo '({})'")).stdout == "(a b)\n(c d)\n"
    await run("echo remefs://forbidden | xargs -I{} cat {}/file", status=2)


async def test_recursive_diff_uses_raw_bytes_and_repeated_exclusions(tmp_path, run):
    for name in ("left", "right"):
        root = tmp_path / "project" / name / "lib"
        root.mkdir(parents=True)
        (root / "data").write_bytes(b"\xff\x00\n")
    right = tmp_path / "project/right/lib"
    (right / "extra.pyc").touch()
    (right / "cache").mkdir()
    cmd = f"diff -qr -x cache -x '*.pyc' {ROOT}/left {ROOT}/right"
    assert not (await run(cmd)).stdout
    (right / "data").write_bytes(b"\xff\x00x")
    assert (await run(cmd, status=1)).stdout == f"Files {ROOT}/left/lib/data and {ROOT}/right/lib/data differ\n"
    (right / "data").unlink()
    assert (await run(cmd, status=1)).stdout == f"Only in {ROOT}/left/lib: data\n"


@pytest.mark.parametrize(
    ("cmd", "expected"),
    [
        ("seq 8 | head -5 | tail -2", "4\n5\n"),
        ("printf '中文ABC\\n' | cut -c1-2,5-", "中文C\n"),
        ("seq 6 | sed -n '1,2p;5,$p'", "1\n2\n5\n6\n"),
        ("printf 'a\\nb' | sed -n '$p'", "b"),
        ("seq 4 | sed -n '2,3{=;p;}'", "2\n2\n3\n3\n"),
        ("printf '1G\\n10M\\n2M\\n' | sort -h", "2M\n10M\n1G\n"),
        ("printf 'x\\na\\nb\\n' | grep -nE 'a|b'", "2:a\n3:b\n"),
    ],
)
async def test_native_text_filters(run, cmd, expected):
    assert (await run(cmd)).stdout == expected


async def test_help_is_scoped_and_does_not_treat_literal_patterns_as_options(run):
    help_result = await run("rg --help")
    assert "--glob" in help_result.stdout and "remefs://" in help_result.stdout
    await run("head --help", status=2, allowed=CallScope(commands=[]))
    assert "Usage: python" in (await run("python --help")).stdout
    assert (await run("printf '%s' --help | rg -- --help")).stdout.strip() == "--help"


async def test_quiet_search_stops_before_opening_next_input(tmp_path, run):
    (tmp_path / "project/first.txt").write_text("match\n", newline="\n")
    result = await run(f"rg -q match {ROOT}/first.txt {ROOT}/missing.txt")
    assert not result.stdout and not result.stderr


async def test_xargs_rechecks_replaced_arguments_and_permissions(run, filesystem):
    await run(
        "echo 'hello' | xargs -I{} echo {}",
        allowed=CallScope(commands=["xargs", "echo"]),
    )
    await run(
        "echo 'remefs://project' | xargs -I{} ls {}",
        status=2,
        allowed=CallScope(commands=["xargs", "echo"]),
    )
    filesystem.limits.max_xargs_arg_bytes = 100
    result = await run("printf '%060d' 1 | xargs -I{} echo {}{}", status=2)
    assert result.error["code"] == "limit_exceeded"


async def test_metadata_and_trailing_slash_globs(tmp_path, run):
    (tmp_path / "project/one/logs").mkdir(parents=True)
    (tmp_path / "project/one/logs/result.txt").write_text("ok")
    (tmp_path / "project/two").mkdir()
    (tmp_path / "project/two/logs").touch()
    lines = (await run(f"ls -iltT {ROOT}/*/logs/")).stdout.splitlines()
    assert len(lines) == 1 and lines[0].endswith(" result.txt")
    if hasattr(os.stat_result, "st_blocks"):
        expected = (os.stat(tmp_path / "project/one/logs/result.txt").st_blocks + 1) // 2
        result = await run(f"ls -ls {ROOT}/one/logs")
        assert result.stdout.split()[0] == str(expected)


async def test_count_output_distinguishes_rg_and_grep(tmp_path, run):
    (tmp_path / "project/a.py").write_text("one\none\n", newline="\n")
    (tmp_path / "project/b.py").write_text("two\n", newline="\n")
    assert (await run(f"rg -c one {ROOT}")).stdout == f"{ROOT}/a.py:2\n"
    assert (await run(f"rg --count none {ROOT}/b.py", status=1)).stdout == ""
    assert (await run(f"rg -c --include-zero none {ROOT}/b.py", status=1)).stdout == "0\n"
    assert (await run(f"grep -c none {ROOT}/b.py", status=1)).stdout == "0\n"


@pytest.mark.parametrize("command", ["rg", "grep"])
async def test_search_context_only_separates_disjoint_groups(tmp_path, run, command):
    (tmp_path / "project/events").write_text("before\nhit\nhit\nafter\nskip\nsecond\nhit\nend\n", newline="\n")
    result = await run(f"{command} -n -C1 hit {ROOT}/events")
    assert result.stdout == "1-before\n2:hit\n3:hit\n4-after\n--\n6-second\n7:hit\n8-end\n"
    assert (await run(f"{command} -n hit {ROOT}/events")).stdout == "2:hit\n3:hit\n7:hit\n"


async def test_globs_match_components_and_keep_hidden_directories_scoped(tmp_path, run):
    folder = tmp_path / "project/src"
    for name in ("a.py", ".env.py", "nested/b.py", ".cache/c.py"):
        file = folder / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text("hit\n", newline="\n")
    cmd = f"rg --files {ROOT}/src"
    assert (await run(f"{cmd} -g '**/src/*.py' | sort")).stdout.splitlines() == [
        f"{ROOT}/src/.env.py",
        f"{ROOT}/src/a.py",
    ]
    recursive = (await run(f"{cmd} -g '**/src/**/*.py' | sort")).stdout.splitlines()
    assert recursive == [f"{ROOT}/src/.env.py", f"{ROOT}/src/a.py", f"{ROOT}/src/nested/b.py"]
    assert (await run(f"{cmd} --hidden -g '*.py' | wc -l")).stdout == "4\n"
    assert (await run(f"{cmd} -g '!*.md' | wc -l")).stdout == "2\n"
    assert (await run(f"find {ROOT}/src -name '*.py' | wc -l")).stdout == "4\n"
    assert (await run(f"ls -1 {ROOT}/src")).stdout == "a.py\nnested\n"
    assert (await run(f"ls -1p {ROOT}/src")).stdout == "a.py\nnested/\n"
    allowed = CallScope(read_paths=[f"{ROOT}/src/a.py"])
    assert (await run(f"find {ROOT}/src -type f", allowed=allowed)).stdout == f"{ROOT}/src/a.py\n"
    assert (await run(f"{cmd} -g '*.py'", allowed=allowed)).stdout == f"{ROOT}/src/a.py\n"


async def test_named_search_reports_path_and_keeps_limit_fatal(tmp_path, run, filesystem):
    (tmp_path / "project/big.svg").write_text("a" * 1000)
    filesystem.limits.max_record_bytes = 64
    result = await run(f"rg missing {ROOT} 2>/dev/null || echo recovered", status=2)
    assert result.error["code"] == "limit_exceeded" and result.error["details"]["path"] == f"{ROOT}/big.svg"
    assert f"{ROOT}/big.svg" in result.stderr and not result.stdout
