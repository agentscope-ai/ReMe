"""Identical input files and outcome comparisons for live and recorded GNU/Linux cases."""

from dataclasses import dataclass, field

from reme.core.schema.file_path import RemePath

ROOT = "remefs://project"
INITIAL = {"a": "a\nb\na\n", "b": "old\n"}


@dataclass(frozen=True)
class Outcome:
    code: int = 0
    stdout: str = ""
    stderr: bool = False
    changes: dict[str, str | None] = field(default_factory=dict)


def changes(tree):
    """A trailing slash marks a directory. None denotes a removal."""
    initial = {**INITIAL, "d/": ""}
    return {path: tree.get(path) for path in initial.keys() | tree.keys() if tree.get(path) != initial.get(path)}


async def run_case(fs, scope, script):
    root = RemePath.parse(ROOT)
    async with fs.files(scope=scope) as files:
        await files.mkdir(root.child("d"))
        for name, text in INITIAL.items():
            await files.write_bytes(root.child(name), text.encode())

    result = await fs.shell({"cmd": script.replace("@", ROOT)}, scope=scope)
    assert not result.truncated and not result.timed_out, result
    tree = {}
    async with fs.files(scope=scope) as files:
        async for info in files.walk(root, hidden=True):
            if info.path == root:
                continue
            name = "/".join(info.path.relative_to(root))
            if info.kind == "directory":
                tree[name + "/"] = ""
            else:
                tree[name] = (await files.collect(info.path)).decode()

    return Outcome(result.exit_code, result.stdout.replace(ROOT, "@"), bool(result.stderr), changes(tree)), result
