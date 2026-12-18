"""Usage and executable examples. Accepted options come from the command parser."""

# Include the command itself in each example so a caller can copy the whole pipeline.
USAGE = {
    "ls": ("[PATH ...]", "ls -lt remefs://daily"),
    "find": ("[ROOT ...] [EXPRESSION]", "find remefs://daily -type f -name '*.md'"),
    "stat": ("PATH ...", "stat remefs://daily/note.md"),
    "tree": ("[PATH ...]", "tree -L 2 remefs://daily"),
    "mkdir": ("DIR ...", "mkdir -p remefs://project/notes"),
    "rmdir": ("DIR ...", "rmdir remefs://project/empty"),
    "touch": ("PATH ...", "touch remefs://project/new.md"),
    "cp": ("SOURCE ... DEST", "cp remefs://daily/note.md remefs://project/copy.md"),
    "mv": ("SOURCE ... DEST", "mv remefs://project/draft.md remefs://project/final.md"),
    "rm": ("PATH ...", "rm remefs://project/example.tmp"),
    "du": ("[PATH ...]", "du -sh remefs://daily"),
    "cat": ("[FILE ...]", "cat -n remefs://daily/note.md"),
    "head": ("[FILE ...]", "head -n 5 remefs://daily/note.md"),
    "tail": ("[FILE ...]", "tail -n 5 remefs://daily/note.md"),
    "nl": ("[FILE ...]", "nl -b a remefs://daily/note.md"),
    "diff": ("LEFT RIGHT", "diff -u remefs://daily/note.md remefs://daily/old.md"),
    "rg": ("PATTERN [PATH ...]", "rg -n -g '*.md' TODO remefs://daily"),
    "grep": ("PATTERN [PATH ...]", "grep -n TODO remefs://daily/note.md"),
    "sed": ("SCRIPT [FILE ...]", "sed -n '1,5p' remefs://daily/note.md"),
    "wc": ("[FILE ...]", "wc -l remefs://daily/note.md"),
    "sort": ("[FILE ...]", "sort -u remefs://daily/note.md"),
    "python": ("-c CODE", "python -c 'print(sum(range(10)))'"),
    "uniq": ("[FILE ...]", "uniq -c remefs://daily/note.md"),
    "cut": ("-f LIST|-c LIST [FILE ...]", "cut -d ' ' -f 1 remefs://daily/note.md"),
    "tr": ("SET1 [SET2]", "tr a-z A-Z < remefs://daily/note.md"),
    "paste": ("[FILE ...]", "paste remefs://daily/note.md remefs://daily/old.md"),
    "comm": ("LEFT RIGHT", "comm -12 remefs://daily/note.md remefs://daily/old.md"),
    "echo": ("[TEXT ...]", "echo 'hello world'"),
    "date": ("[+FORMAT]", "date -u +%Y-%m-%d"),
    "sleep": ("DURATION ...", "sleep 0.1"),
    "printf": ("FORMAT [ARG ...]", r"printf '%s\n' hello"),
    "tee": ("FILE ...", "tee --create-only remefs://project/new.txt < remefs://daily/note.md"),
    "seq": ("[FIRST [STEP]] LAST", "seq 1 3"),
    "basename": ("PATH [SUFFIX]", "basename remefs://daily/note.md .md"),
    "dirname": ("PATH", "dirname remefs://daily/note.md"),
    "jq": ("[FILTER] [FILE ...]", "jq -n --arg label hello '$label'"),
    "awk": ("PROGRAM [FILE ...]", "awk '{print $1}' remefs://daily/note.md"),
    "base64": ("[FILE ...]", "base64 remefs://daily/note.md"),
    "xxd": ("[FILE ...]", "xxd -p remefs://daily/note.md"),
    "md5sum": ("[FILE ...]", "md5sum remefs://daily/note.md"),
    "sha256sum": ("[FILE ...]", "sha256sum remefs://daily/note.md"),
    "xargs": ("[COMMAND [ARG ...]]", "find remefs://daily -type f -print0 | xargs -0 -n 1 wc -l"),
    "test": ("EXPRESSION", "test -f remefs://daily/note.md"),
    "[": ("EXPRESSION ]", "[ -d remefs://daily ]"),
}

_TEST = "Use -e, -f, -d, -s for files, -n or -z for strings, = or != for text, -eq/-ne/-lt/-le/-gt/-ge for integers."
_DEST = "Existing files require --overwrite. Multiple sources require an existing destination directory."
_NOTES = {
    "cp": "-r copies directories. " + _DEST,
    "mv": _DEST,
    "find": "Use -type f or -type d. Predicates are combined with AND. Use ! to negate and -o for OR.",
    "rg": "Search recursively or read piped stdin. Use --files [PATH ...] to list files without a pattern.",
    "grep": "Use -r for directories. A search with no matches exits with status 1.",
    "diff": "Exit status 1 means the files differ.",
    "sed": "Use -n for selected lines. -i edits writable files separately, without stdin or a backup suffix.",
    "tee": "Use -a to append. --create-only excludes -a and --expected-version. A version needs one target.",
    "comm": "Both inputs must be sorted.",
    "uniq": "Only adjacent equal lines are grouped.",
    "python": "Run static code in a fresh WASI sandbox. Use reme for authorized workspace files.",
    "xargs": "Use -0 with find -print0. Choose a fixed command. -I and -n are mutually exclusive.",
    "test": _TEST,
    "[": _TEST,
}


def command_help(name, spec):
    arguments, example = USAGE[name]
    prefix = "-" if name == "find" else "--"
    options = [*(f"-{k}" for k in spec.flags), *(f"-{k} VALUE" for k in spec.values)]
    options.extend(prefix + k for k in spec.long_flags)
    options.extend(prefix + k + (" NAME VALUE" if name == "jq" else " VALUE") for k in spec.long_values)
    if name == "find":
        options.extend(["!", "-o"])
    if name in ("head", "tail"):
        options.append("-N")
    prefix = "[OPTIONS] " if options and name not in ("find", "python") else ""
    usage = f"{name} {prefix}{arguments}"
    lines = ["Usage: " + usage, "Options: " + " ".join([*options, "--help"])]
    if "[FILE ...]" in arguments:
        lines.append("Use remefs:// paths or pass stdin from a pipe or < when no file is given.")
    if name in _NOTES:
        lines.append(_NOTES[name])
    lines.append(f"Example: {example}")
    return "\n".join(lines) + "\n"
