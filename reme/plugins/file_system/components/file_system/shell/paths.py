"""Shell path operands and glob matching over the authorized file view."""

import fnmatch
import re
from contextlib import aclosing
from dataclasses import dataclass
from urllib.parse import unquote

from reme.core.schema.file_path import RemePath, decode_part
from reme.core.schema.file_system_error import FileSystemError

from .words import literal_glob

# These commands report ordinary path errors in operand order and continue.
PER_OPERAND = frozenset({"cat", "find", "ls", "mkdir", "rm", "rmdir", "stat", "tee", "touch"})


async def checked_operands(command, files, errors):
    if not command.operands and command.name in ("ls", "find"):
        yield files.fs.default_root
    for path in command.operands:
        if path.endswith("/"):
            try:
                await check_trailing_slash(files, RemePath.parse(path), command)
            except FileSystemError as exc:
                await errors.report(exc)
                continue
        yield path


async def check_trailing_slash(files, path, command=None, index=None):
    """Check the directory requirement lost when RemePath normalizes an operand."""
    name = command.name if command is not None else None
    # Lexical operations, predicates and directory creation handle their own paths.
    if name in ("basename", "dirname", "test", "[", "mkdir"):
        return
    info = await files.exists(path, navigation=True)
    if info is None:
        if name in ("cp", "mv") and len(command.operands) == 2 and index == command.operand_positions[-1]:
            # Only a directory source can create a missing DEST/.
            info = await files.stat(command.operands[0])
        elif (name == "rm" and "f" in command.options) or (name == "touch" and "c" in command.options):
            return
        else:
            raise FileSystemError("not_found", f"directory does not exist: {path}")
    if info.kind != "directory":
        raise FileSystemError("not_directory", f"not a directory: {path}")
    if command is None or name == "tee":
        raise FileSystemError("is_directory", f"expected a file: {path}")


@dataclass(frozen=True)
class RemePathPattern:
    root: RemePath
    matchers: tuple[str, ...]
    directories_only: bool

    @classmethod
    def parse(cls, raw):
        if not raw.startswith("remefs://") or "#" in raw or "\\" in raw:
            raise FileSystemError("invalid_path", "glob requires a remefs URI")
        tail = raw[9:].removesuffix("/")
        root = RemePath()
        prefix, matchers, dynamic = [], [], False
        for segment in tail.split("/") if tail else ():
            decoded = decode_part(segment)
            if "**" in segment:
                raise FileSystemError("invalid_path", "recursive shell glob is unsupported; use find or rg")
            dynamic |= any(char in segment for char in "*?[")
            if not dynamic:
                prefix.append(decoded)
            pieces = re.split(r"((?:%[0-9a-fA-F]{2})+)", segment)
            matchers.append(
                "".join(
                    (
                        literal_glob(unquote(piece, encoding="utf-8", errors="strict"))
                        if piece.startswith("%")
                        else piece
                    )
                    for piece in pieces
                    if piece
                )
            )
        return cls(root.join(tuple(prefix)), tuple(matchers), raw.endswith("/"))


async def expand_pattern(raw, files):
    """Match one component at a time. Only an explicit leading dot selects hidden entries."""
    pattern = RemePathPattern.parse(raw)
    components = pattern.matchers[len(pattern.root.parts) :]
    parents = [pattern.root]
    for depth, matcher in enumerate(components, 1):
        files.check_depth(depth)
        final = depth == len(components)
        matches = []
        for parent in parents:
            async with aclosing(files.iterdir(parent, hidden=matcher.startswith("."))) as children:
                async for info in children:
                    if info.kind != "directory" and (not final or pattern.directories_only):
                        continue
                    if final and not files.scope.allows(info.path):
                        continue
                    if fnmatch.fnmatchcase(info.path.name, matcher):
                        matches.append(info.path)
        parents = matches
    return sorted(map(str, parents))
