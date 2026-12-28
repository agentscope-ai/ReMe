"""Compare independent ReMe workspaces with a live GNU/Linux reference."""

import os
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from benchmark.performance.fixtures import BACKENDS, project
from reme.core.schema.file_path import RemePath
from reme.plugins.file_system.components.file_system.shell.parser import (
    Command,
    Parser,
    Pipeline,
)
from reme.plugins.file_system.components.file_system.shell.registry import SPECS
from reme.plugins.file_system.components.storage import SQLiteStorage

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs Linux and GNU tools")
ROOT = RemePath.parse("remefs://project")
CASES = [
    line
    for line in Path(__file__).with_name("cases.txt").read_text(encoding="utf-8").splitlines()
    if line and not line.startswith("#")
] + [
    "cat <<'EOF'\nhello\nEOF\n",
    "word=hello; cat <<EOF\n$word\nEOF\n",
    "cat <<'EOF' | jq -s 'length'\n1\n2\nEOF\n",
    "python3 - <<'PY'\nprint(7)\nPY\n",
    "python <<'PY'\nprint('hello')\nPY\n",
]

INITIAL = {"a": "a\nb\na\n", "b": "old\n"}


@dataclass(frozen=True)
class Outcome:
    code: int = 0
    stdout: str = ""
    stderr: bool = False
    changes: dict[str, str | None] = field(default_factory=dict)


@dataclass(frozen=True)
class Difference:
    linux: Outcome
    reme: Outcome
    sqlite: Outcome | None = None


# Keep these out of the parity count. Pin both sides so even a fix requires
# moving the script into cases.txt and comparing it directly with Bash.
REJECTED = Outcome(2, stderr=True)
EXIT_STATUS = Difference(Outcome(1, stderr=True), REJECTED)
LOCAL_METADATA = Difference(Outcome(stdout="@/a\n"), Outcome(stdout="@/a\n"), sqlite=REJECTED)
TREE = Difference(
    Outcome(stdout="\n2 directories, 2 files\n`-- d\n@\n|-- a\n|-- b\n"), Outcome(stdout="  a\n  b\n  d\n@\n")
)
DIFFERENCES = {
    "ls -i @/a | awk '{print $NF}'": LOCAL_METADATA,
    "ls -s @/a | awk '{print $NF}'": LOCAL_METADATA,
    # Directory enumeration order varies by filesystem.
    "tree @ | sort": TREE,
    "tree -L 1 @ | sort": TREE,
    "tree @/d": Difference(Outcome(stdout="@/d\n\n0 directories, 0 files\n"), Outcome(stdout="@/d\n")),
    "cp @/a @/a": EXIT_STATUS,
    "stat --json @/a": EXIT_STATUS,
    "echo x | tee --create-only @/a": EXIT_STATUS,
    "echo x | tee --expected-version old @/a": EXIT_STATUS,
    # GNU cp/mv can make partial changes before returning an error.
    "cp -r @/d @/d/sub": Difference(Outcome(1, stderr=True, changes={"d/sub/": ""}), REJECTED),
    # ReMe preserves the destination when an upstream read fails.
    "cat @/no > @/b": Difference(Outcome(1, stderr=True, changes={"b": ""}), Outcome(1, stderr=True)),
    "cat @/no @/a | head -n 1 > @/b": Difference(
        Outcome(0, stderr=True, changes={"b": "a\n"}), Outcome(1, stderr=True)
    ),
    "wc -l @/a @/b": Difference(
        Outcome(stdout=" 3 @/a\n 1 @/b\n 4 total\n"), Outcome(stdout="3 @/a\n1 @/b\n4 total\n")
    ),
    "od @/a": Difference(Outcome(stdout="0000000 005141 005142 005141\n0000006\n"), REJECTED),
    "echo @/*": Difference(Outcome(stdout="@/a @/b @/d\n"), Outcome(stdout="@/*\n")),
}


def changes(tree):
    """A trailing slash marks a directory. None denotes a removal."""
    initial = {**INITIAL, "d/": ""}
    return {path: tree.get(path) for path in initial.keys() | tree.keys() if tree.get(path) != initial.get(path)}


def linux_result(script):
    with TemporaryDirectory() as folder:
        root = Path(folder) / "project"
        (root / "d").mkdir(parents=True)
        for name, text in INITIAL.items():
            (root / name).write_text(text)
        result = subprocess.run(
            ["bash", "--noprofile", "--norc", "-c", script.replace("@", "project")],
            cwd=folder,
            env={"PATH": os.environ["PATH"], "LC_ALL": "C", "TZ": "UTC", "HOME": folder},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10,
        )
        tree = {}
        for entry in root.rglob("*"):
            name = str(entry.relative_to(root))
            if entry.is_dir():
                tree[name + "/"] = ""
            else:
                tree[name] = entry.read_bytes().decode()
        return Outcome(
            result.returncode,
            result.stdout.decode().replace("project", "@"),
            bool(result.stderr),
            changes(tree),
        )


@pytest.fixture(scope="module", autouse=True)
def tools():
    required = ["bash", "find", "rg", "tree", "jq", "gawk", "xxd", "python", "python3"]
    missing = [cmd for cmd in required if not shutil.which(cmd)]
    assert not missing, f"Missing Linux test tools: {missing}"


def test_command_coverage():
    assert len(CASES) == len(set(CASES))
    assert not set(CASES).intersection(DIFFERENCES)
    scripts = defaultdict(set)
    options = defaultdict(set)
    parser = Parser()
    for script in [*CASES, *DIFFERENCES]:
        for _, node in parser.parse(script):
            if not isinstance(node, Pipeline):
                continue
            for cmd in node.commands:
                if not isinstance(cmd, Command):
                    continue
                name, *args = [word.text for word in cmd.words]
                if name == "python3":
                    name = "python"
                scripts[name].add(script)
                options[name].update(arg.partition("=")[0] for arg in args if arg.startswith("-"))
    gaps = []
    for name, spec in SPECS.items():
        if len(scripts[name]) < 3:
            gaps.append(f"{name} needs at least three scripts")
        prefix = "-" if name == "find" else "--"
        flags = {"-" + key for key in spec.flags + spec.values}
        flags.update(prefix + key for key in (*spec.long_flags, *spec.long_values))
        if missing := flags - options[name]:
            gaps.append(f"{name} needs cases for {sorted(missing)}")
    assert not gaps, "\n".join(gaps)


async def reme_result(backend, folder, script):
    async with project(backend, folder) as (fs, scope):
        async with fs.files(scope=scope) as files:
            await files.mkdir(ROOT.child("d"))
            for name, text in INITIAL.items():
                await files.write_bytes(ROOT.child(name), text.encode())
        result = await fs.shell({"cmd": script.replace("@", str(ROOT))}, scope=scope)
        assert not result.truncated and not result.timed_out
        tree = {}
        async with fs.files(scope=scope) as files:
            async for info in files.walk(ROOT, hidden=True):
                if info.path == ROOT:
                    continue
                name = "/".join(info.path.relative_to(ROOT))
                if info.kind == "directory":
                    tree[name + "/"] = ""
                else:
                    tree[name] = (await files.collect(info.path)).decode()
        return Outcome(result.exit_code, result.stdout.replace(str(ROOT), "@"), bool(result.stderr), changes(tree))


@pytest.mark.parametrize("script", CASES)
async def test_against_bash(tmp_path, script, subtests):
    expected = linux_result(script)
    for backend in BACKENDS:
        with subtests.test(backend=backend.__name__):
            actual = await reme_result(backend, tmp_path / backend.__name__, script)
            assert actual == expected, f"{script!r} Linux={expected!r} {backend.__name__}={actual!r}"


@pytest.mark.parametrize("script", DIFFERENCES)
async def test_known_difference(tmp_path, script, subtests):
    expected = DIFFERENCES[script]
    assert linux_result(script) == expected.linux
    for backend in BACKENDS:
        with subtests.test(backend=backend.__name__):
            actual = await reme_result(backend, tmp_path / backend.__name__, script)
            target = expected.sqlite if backend is SQLiteStorage and expected.sqlite else expected.reme
            assert actual == target
