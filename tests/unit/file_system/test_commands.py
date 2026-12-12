import hashlib

import pytest

from reme.schema.shell import ShellRequest


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cmd,expected,status",
    [
        ("cat remefs://digest/a.md", "a 2\nb 1\na 2\n", 0),
        ("head -n 1 remefs://digest/a.md", "a 2\n", 0),
        ("tail -n 1 remefs://digest/a.md", "a 2\n", 0),
        ("tail -n +2 remefs://digest/a.md", "b 1\na 2\n", 0),
        ("head -c 3 remefs://digest/a.md", "a 2", 0),
        ("nl -b a -w 1 -s : remefs://digest/a.md", "1:a 2\n2:b 1\n3:a 2\n", 0),
        ("wc -l remefs://digest/a.md", "3 remefs://digest/a.md\n", 0),
        ("cut -d ' ' -f 2 remefs://digest/a.md", "2\n1\n2\n", 0),
        ("sort -n -k 2,2 remefs://digest/a.md", "b 1\na 2\na 2\n", 0),
        ("sort -u remefs://digest/a.md | uniq -c", "      1 a 2\n      1 b 1\n", 0),
        ("tr a-z A-Z < remefs://digest/a.md", "A 2\nB 1\nA 2\n", 0),
        ("sed -n '2,3p' remefs://digest/a.md", "b 1\na 2\n", 0),
        ("sed 's/a/A/g' remefs://digest/a.md", "A 2\nb 1\nA 2\n", 0),
        ("sed -E 's/[ab]/X/g' remefs://digest/a.md", "X 2\nX 1\nX 2\n", 0),
        ("awk '{sum += $2} END {print sum}' remefs://digest/a.md", "5\n", 0),
        ("printf '%s\\n' b a | sort", "a\nb\n", 0),
        ("seq 2 2 6", "2\n4\n6\n", 0),
        ("printf '%0.1f' -1.5", "-1.5", 0),
        ("echo -n hello | base64 -w 0 | base64 -d", "hello", 0),
        ("echo -n abc | xxd -p | xxd -r -p", "abc", 0),
        ('echo \'{"name":"ReMe"}\' | jq -r .name', "ReMe\n", 0),
        ("jq -nc --arg word ReMe '{name:$word}'", '{"name":"ReMe"}\n', 0),
        ("basename remefs://digest/a.md .md", "a\n", 0),
        ("dirname remefs://digest/a.md", "remefs://digest\n", 0),
        ("grep -n -F 'b 1' remefs://digest/a.md", "2:b 1\n", 0),
        ("rg -n -F 'b 1' remefs://digest", "remefs://digest/a.md:2:b 1\n", 0),
        ("rg absent remefs://digest/a.md", "", 1),
        ("test -f remefs://digest/a.md && echo yes", "yes\n", 0),
        ("[ 2 -lt 3 ] && echo yes", "yes\n", 0),
        ("test -e remefs://digest/missing || echo no", "no\n", 0),
        ("test -e remefs://digest/missing; for p in; do echo bad; done", "", 0),
        ("for p in one;\n\ndo\necho $p\ndone", "one\n", 0),
        ("rg -q -l a remefs://digest/a.md", "", 0),
        ("echo a b | xargs -n 1 echo prefix", "prefix a\nprefix b\n", 0),
        ("find remefs://digest -type f -name '*.md' -print0", "remefs://digest/a.md\0", 0),
        ("paste remefs://digest/a.md remefs://digest/a.md", "a 2\ta 2\nb 1\tb 1\na 2\ta 2\n", 0),
        ("comm remefs://digest/sorted.txt remefs://digest/sorted.txt", "\t\ta\n\t\tb\n", 0),
    ],
)
async def test_command_contracts_run_the_real_native_engine(filesystem, scope, cmd, expected, status):
    (filesystem.workspace_path / "digest/a.md").write_text("a 2\nb 1\na 2\n", newline="\n")
    (filesystem.workspace_path / "digest/sorted.txt").write_text("a\nb\n", newline="\n")
    result = await filesystem.shell(ShellRequest(cmd=cmd), scope=scope)
    assert result.exit_code == status, result
    assert result.stdout == expected
    assert filesystem.engine.native.active_streams == filesystem.engine.native.allocated_bytes == 0


@pytest.mark.asyncio
async def test_mutations_and_recursive_transfers_record_completed_paths(filesystem, scope):
    cmd = (
        "mkdir -p remefs://digest/a; printf hello > remefs://digest/a/note.md; "
        "cp -r remefs://digest/a remefs://digest/b; "
        "mv remefs://digest/b remefs://digest/c; rm -r remefs://digest/a; "
        "touch remefs://digest/empty; rmdir remefs://digest/c"
    )
    result = await filesystem.shell(ShellRequest(cmd=cmd), scope=scope)
    assert result.exit_code == 2 and result.error["code"] == "not_empty"
    assert (filesystem.workspace_path / "digest/c/note.md").read_text() == "hello"
    assert not (filesystem.workspace_path / "digest/a").exists()
    assert {"remefs://digest/a", "remefs://digest/c", "remefs://digest/empty"} <= set(
        result.model_dump(mode="json")["changed_paths"]
    )
    from reme.schema.shell import EditRequest

    await filesystem.edit(EditRequest(path="remefs://digest/c/note.md", old="hello", new="world"), scope=scope)
    result = await filesystem.shell(
        ShellRequest(cmd="cat remefs://digest/c/note.md | tee remefs://digest/copy.md " "> remefs://digest/output.md"),
        scope=scope,
    )
    assert result.exit_code == 0
    assert (
        (filesystem.workspace_path / "digest/copy.md").read_bytes()
        == (filesystem.workspace_path / "digest/output.md").read_bytes()
        == b"world"
    )


@pytest.mark.asyncio
async def test_checksums_use_original_bytes_and_diff_retains_status(filesystem, scope):
    raw = b"\xef\xbb\xbfhello\r\n"
    (filesystem.workspace_path / "digest/a").write_bytes(raw)
    (filesystem.workspace_path / "digest/b").write_text("different\n", newline="\n")
    for name, algorithm in (("md5sum", "md5"), ("sha256sum", "sha256")):
        result = await filesystem.shell(ShellRequest(cmd=f"{name} remefs://digest/a"), scope=scope)
        assert result.stdout == hashlib.new(algorithm, raw).hexdigest() + "  remefs://digest/a\n"
    result = await filesystem.shell(
        ShellRequest(cmd="diff remefs://digest/a remefs://digest/b > remefs://digest/diff"),
        scope=scope,
    )
    assert result.exit_code == 1 and (filesystem.workspace_path / "digest/diff").read_text().startswith("---")


@pytest.mark.asyncio
async def test_navigation_and_capacity_stay_inside_scope(filesystem, scope):
    (filesystem.workspace_path / "digest/a.md").write_text("a")
    for cmd in (
        "ls -l remefs://digest",
        "tree -L 2 remefs://digest",
        "stat remefs://digest/a.md",
        "du -ab remefs://digest",
    ):
        result = await filesystem.shell(ShellRequest(cmd=cmd), scope=scope)
        assert result.exit_code == 0, result
        assert "a.md" in result.stdout
