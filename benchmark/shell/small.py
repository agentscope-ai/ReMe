"""Warm reads of small UTF-8 files, with an optional second Local checkout."""

import hashlib
from pathlib import Path

from .cases import Case
from .runners import runners
from .suite import measure_tasks, system_info


def note(size, index=0):
    """64-byte lines with a distinct note ID and one match per eight lines."""
    lines = []
    for n in range(size // 64):
        state = "TODO" if n % 8 == 0 else "DONE"
        prefix = f"{state} {index:03} {n:04} 核对接口 "
        lines.append(prefix + "." * (63 - len(prefix.encode())) + "\n")
    return "".join(lines)


def workloads():
    for size in (128, 512, 1024, 2048, 4096, 8192, 16384, 32768):
        text = note(size)
        label = f"{size}B" if size < 1024 else f"{size // 1024}KiB"
        cases = [Case(f"cat-{label}", "cat @/note.md", text)]
        if size == 8192:
            lines = text.splitlines(keepends=True)
            hits = "".join(f"{n + 1}:{lines[n]}" for n in range(0, len(lines), 8))
            cases.extend(
                [
                    Case("head", "head -n 5 @/note.md", "".join(lines[:5])),
                    Case("tail", "tail -n 5 @/note.md", "".join(lines[-5:])),
                    Case("range", "sed -n '61,65p' @/note.md", "".join(lines[60:65])),
                    Case("count", "wc -l < @/note.md", "128\n"),
                    Case("grep", "grep -n '^TODO ' @/note.md", hits),
                    Case("rg", "rg -n '^TODO ' @/note.md", hits),
                    Case("miss", "rg BLOCKED @/note.md", code=1),
                    Case("preview", "grep '^TODO ' @/note.md | head -n 3", "".join(lines[:24:8])),
                ]
            )
        yield {"note.md": text}, cases

    for count, size in ((4, 4096), (64, 256), (4, 1024), (16, 1024), (32, 1024)):
        files = {f"{i:03}.md": note(size, i) for i in range(count)}
        cases = [Case(f"cat-{count}x{size}", "cat @/*.md", "".join(files.values()))]
        if size == 1024:
            matches = "".join(f"project/{name}:1:{text.splitlines()[0]}\n" for name, text in files.items())
            cases.extend(
                [
                    Case(f"rg-{count}", "rg -n '^TODO ... 0000 ' @", matches, paths=True),
                    Case(f"miss-{count}", "rg BLOCKED @", code=1),
                    Case(f"count-{count}", "cat @/*.md | wc -l", f"{count * 16}\n"),
                ]
            )
        yield files, cases


def source_digest(root):
    if not (root / "reme/__init__.py").is_file():
        raise ValueError("Expected a ReMe source checkout")
    digest = hashlib.sha256()
    for path in sorted((root / "reme").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


async def run(args):
    sources = {"current": source_digest(Path(__file__).resolve().parents[2])}
    if args.baseline:
        sources["baseline"] = source_digest(args.baseline)
    async with runners("warm", baseline=args.baseline) as group:
        tasks = await measure_tasks(group, workloads(), args.repeats, "small")
    return dict(environment=system_info(), repeats=args.repeats, reme_python_sha256=sources, small=tasks)
