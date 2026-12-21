"""Usage and executable examples. Accepted options come from the command parser."""

# Include the command itself in each example so a caller can copy the whole pipeline.
USAGE = {
    "ls": ("[PATH ...]", "ls -lt remefs://project"),
    "find": ("[ROOT ...] [EXPRESSION]", "find remefs://project -type f -name '*.md'"),
    "stat": ("PATH ...", "stat remefs://project/note.md"),
    "tree": ("[PATH ...]", "tree -L 2 remefs://project"),
    "mkdir": ("DIR ...", "mkdir -p remefs://project/notes"),
    "rmdir": ("DIR ...", "rmdir remefs://project/empty"),
    "touch": ("PATH ...", "touch remefs://project/new.md"),
    "cp": ("SOURCE ... DEST", "cp remefs://project/note.md remefs://project/copy.md"),
    "mv": ("SOURCE ... DEST", "mv remefs://project/draft.md remefs://project/final.md"),
    "rm": ("PATH ...", "rm remefs://project/example.tmp"),
    "du": ("[PATH ...]", "du -sh remefs://project"),
    "cat": ("[FILE ...]", "cat -n remefs://project/note.md"),
    "head": ("[FILE ...]", "head -n 5 remefs://project/note.md"),
    "tail": ("[FILE ...]", "tail -n 5 remefs://project/note.md"),
    "nl": ("[FILE ...]", "nl -b a remefs://project/note.md"),
    "diff": ("LEFT RIGHT", "diff -u remefs://project/note.md remefs://project/old.md"),
    "rg": ("PATTERN [PATH ...]", "rg -n -g '*.md' TODO remefs://project"),
    "grep": ("PATTERN [PATH ...]", "grep -n TODO remefs://project/note.md"),
    "sed": ("SCRIPT [FILE ...]", "sed -n '1,5p' remefs://project/note.md"),
    "wc": ("[FILE ...]", "wc -l remefs://project/note.md"),
    "sort": ("[FILE ...]", "sort -u remefs://project/note.md"),
    "python": ("-c CODE", "python -c 'print(sum(range(10)))'"),
    "uniq": ("[FILE ...]", "uniq -c remefs://project/note.md"),
    "cut": ("-f LIST|-c LIST [FILE ...]", "cut -d ' ' -f 1 remefs://project/note.md"),
    "tr": ("SET1 [SET2]", "tr a-z A-Z < remefs://project/note.md"),
    "paste": ("[FILE ...]", "paste remefs://project/note.md remefs://project/old.md"),
    "comm": ("LEFT RIGHT", "comm -12 remefs://project/note.md remefs://project/old.md"),
    "echo": ("[TEXT ...]", "echo 'hello world'"),
    "date": ("[+FORMAT]", "date -u +%Y-%m-%d"),
    "sleep": ("DURATION ...", "sleep 0.1"),
    "printf": ("FORMAT [ARG ...]", r"printf '%s\n' hello"),
    "tee": ("FILE ...", "tee --create-only remefs://project/new.txt < remefs://project/note.md"),
    "seq": ("[FIRST [STEP]] LAST", "seq 1 3"),
    "basename": ("PATH [SUFFIX]", "basename remefs://project/note.md .md"),
    "dirname": ("PATH", "dirname remefs://project/note.md"),
    "jq": ("[FILTER] [FILE ...]", "jq -n --arg label hello '$label'"),
    "awk": ("PROGRAM [FILE ...]", "awk '{print $1}' remefs://project/note.md"),
    "base64": ("[FILE ...]", "base64 remefs://project/note.md"),
    "xxd": ("[FILE ...]", "xxd -p remefs://project/note.md"),
    "md5sum": ("[FILE ...]", "md5sum remefs://project/note.md"),
    "sha256sum": ("[FILE ...]", "sha256sum remefs://project/note.md"),
    "xargs": ("[COMMAND [ARG ...]]", "find remefs://project -type f -print0 | xargs -0 -n 1 wc -l"),
    "test": ("EXPRESSION", "test -f remefs://project/note.md"),
    "[": ("EXPRESSION ]", "[ -d remefs://project ]"),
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


def command_help(name, spec, *, writable=True):
    arguments, example = USAGE[name]
    prefix = "-" if name == "find" else "--"
    options = [*(f"-{k}" for k in spec.flags), *(f"-{k} VALUE" for k in spec.values)]
    options.extend(prefix + k for k in spec.long_flags)
    options.extend(prefix + k + (" NAME VALUE" if name == "jq" else " VALUE") for k in spec.long_values)
    note = _NOTES.get(name)
    if name == "sed" and not writable:
        options = [option for option in options if option not in ("-i", "--in-place")]
        note = "Use -n for selected lines. This Shell is read-only."
    if name == "find":
        options.extend(["!", "-o"])
    if name in ("head", "tail"):
        options.append("-N")
    prefix = "[OPTIONS] " if options and name not in ("find", "python") else ""
    usage = f"{name} {prefix}{arguments}"
    lines = ["Usage: " + usage, "Options: " + " ".join([*options, "--help"])]
    if "[FILE ...]" in arguments:
        lines.append("Use remefs:// paths or pass stdin from a pipe or < when no file is given.")
    if note:
        lines.append(note)
    lines.append(f"Example: {example}")
    return "\n".join(lines) + "\n"
