"""File hits and original-line evidence read through the bound FileSystem."""

import re
from dataclasses import dataclass
from typing import NamedTuple

from ..source import decode


class Source(NamedTuple):
    change_token: str | None
    total: int
    body_offset: int
    indexed: bool
    body_hash: str
    content_hash: str
    byte_count: int


class RankedFile(NamedTuple):
    path: str
    score: float
    coverage: float
    source: Source
    lines: tuple[int, ...]  # Strongest evidence first, in original file coordinates.
    truncated: bool


@dataclass(frozen=True)
class Passage:
    start_line: int
    end_line: int
    matched_lines: list[int]
    content: str


@dataclass(frozen=True)
class FileHit:
    path: str
    score: float
    coverage: float
    passages: list[Passage]
    truncated: bool


def index_source(native, uri, blob):
    native.upsert(uri, blob.body)
    return Source(
        blob.change_token, blob.lines, blob.offset, uri in native, blob.body_hash, blob.content_hash, blob.byte_count
    )


def source_passages(row, blob, radius, budget):
    """Merge touching intervals, spending the shared byte budget on the strongest evidence first."""
    raw = decode(blob).encode()
    ranks = {line: rank for rank, line in enumerate(row.lines)}
    groups = []
    for line in sorted(ranks):
        start, end = max(1, line - radius), min(row.source.total, line + radius)
        if groups and start <= groups[-1][1] + 1:
            groups[-1][1] = end
            groups[-1][2].append(line)
        else:
            groups.append([start, end, [line]])

    needed = {n - 1 for n in ranks}
    for start, end, _ in groups:
        needed.update((start - 1, end))
    offsets = {0: 0, row.source.total: len(raw)}
    needed.difference_update(offsets)
    for n, match in enumerate(re.finditer(b"\n", raw), 1):
        if not needed:
            break
        if n in needed:
            offsets[n] = match.end()
            needed.remove(n)
    passages = []
    truncated = row.truncated
    for start, end, lines in sorted(groups, key=lambda group: min(ranks[n] for n in group[2])):
        first, last = offsets[start - 1], offsets[end]
        if last - first > budget:
            truncated = True
            anchor = min(lines, key=ranks.get)
            start, first = anchor, offsets[anchor - 1]
        content = raw[first : min(last, first + budget)].decode(errors="ignore")
        if not content:
            break
        end = start + content.count("\n") - int(content.endswith("\n"))
        passages.append(Passage(start, end, [n for n in lines if start <= n <= end], content))
        budget -= len(content.encode())
        if budget == 0:
            truncated |= len(passages) < len(groups)
            break
    passages.sort(key=lambda item: item.start_line)
    return FileHit(row.path, row.score, row.coverage, passages, truncated)
