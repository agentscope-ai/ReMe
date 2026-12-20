"""Run from the checkout with python -m benchmark."""

import argparse
import asyncio
import json
from pathlib import Path

from .common import environment, positive


def parse_args():
    parser = argparse.ArgumentParser(prog="python -m benchmark", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    shell = commands.add_parser("shell", help="Bash vs ReMe Local vs ReMe SQLite")
    shell.add_argument("--mode", choices=["warm", "cli", "both"], default="warm")
    shell.add_argument("--sizes", type=positive, nargs="+", default=[100, 1000])
    shell.add_argument("--check-only", action="store_true")
    small = commands.add_parser("small", help="warm reads of small UTF-8 notes")
    small.add_argument("--baseline", type=Path, help="also run Local from this ReMe checkout")
    small.add_argument("--repeats", type=positive, default=60)
    preview = commands.add_parser("preview", help="full search vs first five hits in each Shell")
    preview.add_argument("--files", type=positive, default=100)
    scaling = commands.add_parser("scaling", help="concurrent searches sharing one FileSystem")
    scaling.add_argument("--backend", choices=["local", "sqlite"], required=True)
    scaling.add_argument("--files", type=positive, default=1000)
    scaling.add_argument("--repeats", type=positive, default=4)
    storage = commands.add_parser("storage", help="walk and append")
    storage.add_argument("--files", type=positive, default=1000)
    storage.add_argument("--mib", type=positive, nargs="+", default=[1, 4])
    update = commands.add_parser("update", help="incremental indexing vs rebuild")
    update.add_argument("--sizes", type=positive, nargs="+", default=[100, 1000])
    filters = commands.add_parser("filter", help="candidate filtering vs full ranking")
    filters.add_argument("--sizes", type=positive, nargs="+", default=[20000, 100000])
    for command in (shell, preview, storage, update, filters):
        command.add_argument("--repeats", type=positive, default=30)
    quality = commands.add_parser("quality", help="file hits and evidence recall")
    quality.add_argument("workspace", type=Path)
    quality.add_argument("queries", type=Path, nargs="?", help="labelled JSONL, otherwise sample source text")
    quality.add_argument("--windows", type=positive, nargs="+", default=[8])
    report = commands.add_parser("report", help="render a Shell run as Markdown")
    report.add_argument("source", type=Path)
    report.add_argument("--readme", choices=["en", "zh"], help="only the featured warm cases")
    args = parser.parse_args()
    if args.command == "shell" and (max(args.sizes) > 1000 or len(set(args.sizes)) != len(args.sizes)):
        parser.error("use distinct Shell sizes up to 1000 to stay within output limits")
    if args.command in ("preview", "scaling") and args.files > 1000:
        parser.error("use up to 1000 notes for complete search output")
    return args


def diagnostics(args):
    if args.command == "preview":
        from .shell import preview

        return asyncio.run(preview.run(args))
    if args.command == "scaling":
        from .shell import scaling

        return asyncio.run(scaling.run(args))
    if args.command == "storage":
        from . import storage

        return asyncio.run(storage.run(args))

    from . import search

    if args.command == "quality":
        return search.retrieval(args.workspace, args.queries, args.windows)
    if args.command == "update":
        return [
            search.updates(size, args.repeats, changed=count, delete=delete)
            for size in args.sizes
            for count, delete in [(1, False), (10, False), (1, True)]
            if count <= size
        ]
    return [row for size in args.sizes for row in search.filters(size, args.repeats)]


def main():
    args = parse_args()
    if args.command == "report":
        from .report import render

        print(render(json.loads(args.source.read_text(encoding="utf-8")), args.readme))
        return
    if args.command == "small":
        from .shell import small

        result = asyncio.run(small.run(args))
        print(json.dumps(result, ensure_ascii=False))
        if any(row["errors"] for row in result["small"]):
            raise SystemExit(1)
        return
    if args.command == "shell":
        from .shell import suite

        result = asyncio.run(suite.run(args))
        print(json.dumps(result, ensure_ascii=False))
        for mode in ("warm", "cli"):
            if mode in result and any(row["errors"] for row in result[mode]["checks"] + result[mode]["tasks"]):
                raise SystemExit(1)
        return
    result = dict(
        environment=environment(),
        command=args.command,
        repeats=getattr(args, "repeats", None),
        results=diagnostics(args),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
