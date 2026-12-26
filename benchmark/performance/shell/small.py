"""Warm reads of small UTF-8 files."""

import hashlib
from pathlib import Path

from .cases import Case
from .runners import runners
from .suite import check, measure_tasks, system_info


def note(size, index=0):
    """64-byte lines with a distinct note ID and one match per eight lines."""
    lines = []
    for n in range(size // 64):
        state = "TODO" if n % 8 == 0 else "DONE"
        prefix = f"{state} {index:03} {n:04} 核对接口 "
        lines.append(prefix + "." * (63 - len(prefix.encode())) + "\n")
    return "".join(lines)


def workloads():
    for size in (128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
        text = note(size)
        label = f"{size}B" if size < 1024 else f"{size // 1024}KiB"
        yield {"note.md": text}, [Case(f"cat-{label}", "cat @/note.md", text)]

    for count in (4, 16, 32, 64):
        files = {f"{i:03}.md": note(1024, i) for i in range(count)}
        matches = "".join(f"project/{name}:1:{text.splitlines()[0]}\n" for name, text in files.items())
        yield files, [Case(f"rg-{count}", "rg -n '^TODO ... 0000 ' @", matches, paths=True)]


def source_digest(root):
    if not (root / "reme/__init__.py").is_file():
        raise ValueError("Expected a ReMe source checkout")
    digest = hashlib.sha256()
    for path in sorted((root / "reme").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


async def run(args):
    digest = source_digest(Path(__file__).resolve().parents[3])
    async with runners("warm") as group:
        checks = await check(group)
        tasks = await measure_tasks(group, workloads(), args.repeats, "small")
    return dict(environment=system_info(), repeats=args.repeats, reme_python_sha256=digest, checks=checks, small=tasks)
