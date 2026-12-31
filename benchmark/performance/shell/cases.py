"""Only fixed, reviewed scripts may run in the host shell."""

from dataclasses import dataclass, field

NAMES = ("bash", "local", "sqlite")


@dataclass(frozen=True)
class Case:
    name: str
    script: str
    stdout: str = ""
    code: int = 0
    changes: dict[str, str | None] = field(default_factory=dict)
    paths: bool = False  # Unordered rg records containing filenames.


MON = "# Monday\nTODO trace mail 42\nDONE 核对接口\nTODO test retries\n"
TUE = "# Tuesday\nTODO trace mail 42\nTODO update docs\n"
TASKS = "TODO test retries\nTODO trace mail 42\nTODO update docs\n"
NOTES = {
    "mon.md": MON,
    "tue.md": TUE,
    "empty.md": "",
    "raw.txt": "TODO excluded by glob",
    "two words.txt": "first\n\nlast\n",
    ".hidden.md": "TODO hidden\n",
}
# Each group is an ordered scenario. The write scenario checks every intermediate snapshot.
CHECKS = {
    "read": [
        Case("utf8", "cat @/mon.md", MON),
        Case("empty", "cat @/empty.md"),
        Case("no-newline", "cat @/raw.txt", NOTES["raw.txt"]),
        Case("spaces", "cat '@/two words.txt'", NOTES["two words.txt"]),
        Case("range", "sed -n '2,3p' @/mon.md", "TODO trace mail 42\nDONE 核对接口\n"),
        Case("tail", "tail -n 2 @/tue.md", TUE.split("\n", 1)[1]),
        Case("line-numbers", "grep -n '^TODO ' @/mon.md", "2:TODO trace mail 42\n4:TODO test retries\n"),
        Case("no-match", "rg BLOCKED @/mon.md", code=1),
        Case(
            "glob",
            "rg -n -g '*.md' '^TODO ' @",
            "project/.hidden.md:1:TODO hidden\nproject/mon.md:2:TODO trace mail 42\n"
            "project/mon.md:4:TODO test retries\nproject/tue.md:2:TODO trace mail 42\n"
            "project/tue.md:3:TODO update docs\n",
            paths=True,
        ),
        Case("hidden", "rg --hidden -n hidden @", "project/.hidden.md:1:TODO hidden\n", paths=True),
    ],
    "pipeline": [
        Case("preview", "rg -n '^TODO ' @/mon.md | head -n 1", "2:TODO trace mail 42\n"),
        Case("unique", "cat @/*.md | grep '^TODO ' | sort | uniq", TASKS),
        Case("fields", "grep '^TODO ' @/mon.md | cut -d ' ' -f 2", "trace\ntest\n"),
        Case("loop", 'for note in @/*.md; do head -n 1 "$note"; done', "# Monday\n# Tuesday\n"),
        Case("fallback", "test -s @/empty.md || echo empty", "empty\n"),
        Case("condition", "test -f @/tue.md && echo found", "found\n"),
        Case("last-status", "grep BLOCKED @/mon.md | head -n 1"),
    ],
    "write": [
        Case("redirect", "echo 'TODO trace mail 42' > @/out.txt", changes={"out.txt": "TODO trace mail 42\n"}),
        Case(
            "append",
            "echo 'TODO test retries' >> @/out.txt",
            changes={"out.txt": "TODO trace mail 42\nTODO test retries\n"},
        ),
        Case("tee", "cat @/*.md | grep '^TODO ' | sort -u | tee @/plan.txt", TASKS, changes={"plan.txt": TASKS}),
        Case("move", "mv @/plan.txt @/done.txt", changes={"plan.txt": None, "done.txt": TASKS}),
        Case("remove", "rm @/out.txt", changes={"out.txt": None}),
    ],
}


def log(mib, position="early"):
    """Each line is 128 bytes, with distinct line numbers and UTF-8 text."""
    count = mib * 8192
    hits = {"early": range(8), "late": range(count - 8, count), "one": range(1)}[position]
    lines = []
    for i in range(count):
        prefix = "TODO" if i in hits else "DONE"
        content = f"{prefix} 核对接口 {i:05}"
        lines.append(content + "." * (127 - len(content.encode())) + "\n")
    return lines


def workloads(sizes):
    """Yield a directory of files and its tasks. Only append cases mutate the fixture."""
    for kib in (1, 32):
        text = "x" * (kib * 1024 - 1) + "\n"
        yield {"note.md": text}, [Case(f"cat-{kib}KiB", "cat @/note.md", text)]
    for mib in (1, 4):
        lines = log(mib)
        tasks = [Case(f"sed-{mib}MiB", "sed -n '101,120p' @/log.md", "".join(lines[100:120]))]
        if mib == 4:
            tasks.append(preview(lines, "early"))
        text = "".join(lines)
        tasks.append(Case(f"append-{mib}MiB", "printf x >> @/log.md", changes={"log.md": text + "x"}))
        yield {"log.md": text}, tasks
    for position in ("late", "one"):
        lines = log(4, position)
        yield {"log.md": "".join(lines)}, [preview(lines, position)]
    for size in sizes:
        notes = {}
        hits = []
        unique = set()
        for i in range(size):
            name = f"{i:04}.md"
            task = f"TODO review {i % 10:02}\n"
            notes[name] = (f"# Note {i:04}\n" + task).ljust(1023, ".") + "\n"
            hits.append(f"project/{name}:2:{task}")
            unique.add(task)
        yield notes, [
            Case(f"rg-{size}", "rg -n '^TODO ' @", "".join(hits), paths=True),
            Case(f"miss-{size}", "rg -n '^BLOCKED ' @", code=1),
            Case(f"dedup-{size}", "cat @/*.md | grep '^TODO ' | sort -u", "".join(sorted(unique))),
        ]


def preview(lines, position):
    expected = [f"{i}:{line}" for i, line in enumerate(lines, 1) if line.startswith("TODO ")][:5]
    return Case(f"head-{position}", "rg -n '^TODO ' @/log.md | head -n 5", "".join(expected))
