"""Metadata and mutation commands, all mediated by the current file view."""

import fnmatch
import json
import posixpath
import time
from dataclasses import asdict

from .....schema.file_system import FileSystemError, WriteCondition
from .....schema.shell import EditRequest, WriteRequest
from ..context import inside
from ..files import ScopedFileOps
from ..spec import argument_error, integer


def validate(command):
    name, args, opts = command.name, command.operands, command.options
    if name == "find":
        if opts.get("type", "f") not in ("f", "d"):
            raise argument_error("find -type supports f or d")
        if "maxdepth" in opts:
            integer(opts["maxdepth"])
    if name in ("tree", "du"):
        for option in ("L", "d"):
            if option in opts:
                integer(opts[option])
    if name == "write" and opts.get("overwrite") and opts.get("append"):
        raise argument_error("--overwrite and --append cannot be combined")
    if name == "edit":
        if "old" not in opts or "new" not in opts:
            raise argument_error("edit requires --old and --new")
        EditRequest(
            path=args[0],
            old=opts["old"],
            new=opts["new"],
            replace_all="all" in opts,
            count=integer(opts["count"], minimum=1) if "count" in opts else None,
        )


async def _copy(files, source, target, *, recursive, overwrite):
    info = await files.stat(source)
    if info.kind == "directory":
        if not recursive:
            raise argument_error("copying a directory requires -r")
        if inside(target, source):
            raise argument_error("cannot copy a directory into itself")
        if await files.exists(target) is not None:
            raise FileSystemError("already_exists", f"target already exists: {target}")
        await files.mkdir(target)
        async for child in files.iterdir(source):
            await _copy(
                files, child.path, target + "/" + posixpath.basename(child.path), recursive=True, overwrite=overwrite
            )
    else:
        await files.write_bytes(
            target, files.read_bytes(source), condition=WriteCondition() if overwrite else WriteCondition("missing")
        )


async def _remove(files, path, recursive):
    info = await files.stat(path)
    files.scope.require(path, write=True)
    if info.kind == "directory":
        if not recursive:
            raise argument_error("removing a directory requires -r")
        async for child in files.iterdir(path):
            await _remove(files, child.path, recursive)
        await files.rmdir(path)
    else:
        await files.unlink(path, version=info.version)


async def execute(command, call, stdin, emit):
    name, args, opts = command.name, command.operands, command.options
    files = ScopedFileOps(call)
    if name in ("mkdir", "rmdir", "touch", "rm"):
        for path in args:
            if name == "mkdir":
                await files.mkdir(path, parents="p" in opts)
            elif name == "rmdir":
                await files.rmdir(path)
            elif name == "touch":
                info = await files.exists(path)
                if info is None:
                    if "c" in opts:
                        continue
                    try:
                        await files.write_bytes(path, b"", condition=WriteCondition("missing"))
                        continue
                    except FileSystemError as exc:
                        if exc.code != "already_exists":
                            raise
                    info = await files.stat(path)
                now = time.time_ns()
                await files.set_times(
                    path,
                    atime_ns=now if "a" in opts or "m" not in opts else None,
                    mtime_ns=now if "m" in opts or "a" not in opts else None,
                    expected_version=info.version,
                )
            else:
                try:
                    await _remove(files, path, "r" in opts)
                except FileSystemError as exc:
                    if exc.code != "not_found" or "f" not in opts:
                        raise
        return 0
    if name in ("cp", "mv"):
        sources, destination = args[:-1], args[-1]
        target_info = await files.exists(destination)
        target_directory = target_info is not None and target_info.kind == "directory"
        if len(sources) > 1 and not target_directory:
            raise argument_error("multiple sources require an existing destination directory")
        for source in sources:
            target = posixpath.join(destination, posixpath.basename(source)) if target_directory else destination
            if name == "cp":
                await _copy(files, source, target, recursive="r" in opts, overwrite="overwrite" in opts)
            else:
                await files.rename(source, target, overwrite="overwrite" in opts)
        return 0
    if name in ("write", "edit"):
        if name == "write":
            if "content" in opts:
                content = opts["content"]
            else:
                data = bytearray()
                async for chunk in stdin:
                    data.extend(chunk)
                    if len(data) > call.limits.max_file_bytes:
                        raise FileSystemError("limit_exceeded", "max_file_bytes exceeded")
                try:
                    content = data.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise FileSystemError("invalid_encoding", "write requires UTF-8 stdin") from exc
            request = WriteRequest(
                path=args[0],
                content=content,
                mode="append" if "append" in opts else "replace" if "overwrite" in opts else "create",
                expected_version=opts.get("expected-version"),
            )
            result = await call.fs.operations.write(request, call)
        else:
            request = EditRequest(
                path=args[0],
                old=opts["old"],
                new=opts["new"],
                replace_all="all" in opts,
                count=integer(opts["count"], minimum=1) if "count" in opts else None,
                expected_version=opts.get("expected-version"),
            )
            result = await call.fs.operations.edit(request, call)
        await emit((json.dumps(result.model_dump(), ensure_ascii=False) + "\n").encode())
        return 0
    if name == "stat":
        for path in args:
            info = await files.stat(path)
            await emit((json.dumps(asdict(info), default=str, ensure_ascii=False) + "\n").encode())
        return 0
    if name == "ls":
        for path in args or (".",):
            info = await files.stat(path, navigation=True)
            entries = (
                [child async for child in files.iterdir(path, hidden="a" in opts)]
                if info.kind == "directory"
                else [info]
            )
            for child in sorted(entries, key=lambda item: item.path):
                basename = posixpath.basename(child.path)
                prefix = f"{'d' if child.kind == 'directory' else '-'} {child.size or 0:>8} " if "l" in opts else ""
                await emit((prefix + basename + ("/" if child.kind == "directory" else "") + "\n").encode())
        return 0
    if name in ("find", "tree"):
        depth = integer(opts["L"]) if "L" in opts else integer(opts["maxdepth"]) if "maxdepth" in opts else None
        roots = args or (".",)
        for root in roots:
            async for info in files.walk(root, hidden=name == "tree" and "a" in opts, maxdepth=depth):
                if name == "find":
                    if "type" in opts and (info.kind == "file") != (opts["type"] == "f"):
                        continue
                    if not fnmatch.fnmatchcase(posixpath.basename(info.path), opts.get("name", "*")):
                        continue
                    text = info.path + ("\0" if "print0" in opts else "\n")
                else:
                    relative = posixpath.relpath(info.path, root)
                    level = relative.count("/") + (relative != ".")
                    text = "  " * level + (root if relative == "." else posixpath.basename(info.path)) + "\n"
                await emit(text.encode())
        return 0
    if name == "du":
        apparent = "b" in opts or "apparent-size" in opts
        if not apparent and not call.fs.capabilities.allocated_size:
            raise FileSystemError("unsupported_operation", "backend does not provide physical allocation sizes")
        seen = set()
        for root in args or (".",):
            entries = [entry async for entry in files.walk(root)]
            totals = {}
            for info in reversed(entries):
                value = info.size if apparent else info.allocated_bytes
                if value is None or not apparent and info.file_id is None:
                    raise FileSystemError("unsupported_operation", "backend does not provide allocation metadata")
                if "l" not in opts and info.file_id in seen:
                    value = 0
                seen.add(info.file_id)
                totals[info.path] = totals.get(info.path, 0) + value
                parent = posixpath.dirname(info.path) or "."
                if parent != info.path:
                    totals[parent] = totals.get(parent, 0) + totals[info.path]
            for info in entries:
                if (
                    "s" in opts
                    and info.path != root
                    or "a" not in opts
                    and info.kind != "directory"
                    and info.path != root
                ):
                    continue
                if "d" in opts and posixpath.relpath(info.path, root).count("/") + (info.path != root) > integer(
                    opts["d"]
                ):
                    continue
                value = totals[info.path]
                display = str(value if apparent else (value + 1023) // 1024)
                if "h" in opts:
                    size, unit = float(value), "B"
                    for unit in ("B", "K", "M", "G", "T"):
                        if size < 1024:
                            break
                        size /= 1024
                    display = f"{size:.1f}{unit}"
                await emit(f"{display}\t{info.path}\n".encode())
        return 0
    raise argument_error(f"no file handler for {name}")
