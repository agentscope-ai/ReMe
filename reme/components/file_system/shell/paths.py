"""URI glob matching over the authorized file view."""

import fnmatch
import re
from contextlib import aclosing
from dataclasses import dataclass
from urllib.parse import unquote

from ....schema.file_path import RemePath, decode_part
from ....schema.file_system import FileSystemError
from .words import literal_glob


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
