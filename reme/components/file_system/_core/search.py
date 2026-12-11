"""Shared source selection and native search for rg, grep, and Python RPC."""

import fnmatch
import re
from contextlib import aclosing

from .files import ScopedFileOps
from .spec import argument_error, integer
from .text import utf8


def search_plan(command):
    opts, args = command.options, command.operands
    patterns = opts.get("e", [])
    if not patterns and not opts.get("files"):
        if not args:
            raise argument_error("search requires a pattern")
        patterns, args = [args[0]], args[1:]
    fixed = "F" in opts
    if len(patterns) > 1:
        pattern = "|".join("(?:" + (re.escape(p) if fixed else p) + ")" for p in patterns)
        fixed = False
    else:
        pattern = patterns[0] if patterns else ""
    context = integer(opts.get("C", 0))
    config = dict(
        pattern=pattern,
        fixed=fixed,
        ignore_case="i" in opts,
        context_before=integer(opts.get("B", context)),
        context_after=integer(opts.get("A", context)),
        invert="v" in opts,
        count_only="c" in opts,
        quiet="q" in opts,
        files_with_matches="l" in opts,
        max_count=integer(opts["m"]) if "m" in opts else None,
    )
    return config, args


def selected(path, globs):
    positives = [glob for glob in globs if not glob.startswith("!")] or ["*.md"]
    negatives = [glob[1:] for glob in globs if glob.startswith("!")]
    basename = path.rsplit("/", 1)[-1]

    def matches(glob):
        return fnmatch.fnmatchcase(path if "/" in glob else basename, glob)

    return any(matches(glob) for glob in positives) and not any(matches(glob) for glob in negatives)


class SearchOperation:
    def __init__(self, fs):
        self.fs = fs

    async def paths(self, paths, call, *, recursive=True, globs=()):
        files = ScopedFileOps(call)
        seen = set()
        for path in paths:
            info = await files.stat(path, navigation=True)
            if info.kind == "directory":
                if not recursive:
                    raise argument_error(f"directory requires recursive search: {path}")
                async for entry in files.walk(path):
                    if entry.kind == "file" and selected(entry.path, globs) and entry.path not in seen:
                        seen.add(entry.path)
                        yield entry.path
            elif info.path not in seen:
                seen.add(info.path)
                yield info.path

    async def files(self, paths, call, stdin=None, *, recursive=True, globs=()):
        view = ScopedFileOps(call)
        for path in paths:
            if path == "-":
                yield "-", stdin
            else:
                async for candidate in self.paths([path], call, recursive=recursive, globs=globs):
                    yield candidate, utf8(view.read_bytes(candidate))

    def run(self, configuration, paths, call, stdin=None, **selection):
        return self.fs.engine.run("search", configuration, call, files=self.files(paths, call, stdin, **selection))

    async def events(self, run):
        async with aclosing(run.batches()) as batches:
            async for batch in batches:
                for event in batch.events:
                    yield event
