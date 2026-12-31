"""Bound responses by both row count and encoded message size."""

from collections import deque

from ..schema import FlowError
from ..schema.management import page
from .channel import LIMIT, encode


def collect_page(rows, limit):
    items = []
    remaining = LIMIT - 1024
    cursor = None
    for next_cursor, item in rows:
        if len(items) >= limit or len(data := encode(item)) > remaining:
            if not items:
                raise FlowError("too_large")
            return {"items": items, "next_cursor": cursor}
        items.append(item)
        remaining -= len(data)
        cursor = next_cursor
    return {"items": items, "next_cursor": None}


def bounded_page(rows, req):
    result = page(rows, req)
    start = int(req.cursor or 0)
    pairs = ((str(i), row) for i, row in enumerate(result["items"], start + 1))
    bounded = collect_page(pairs, req.limit)
    bounded["next_cursor"] = bounded["next_cursor"] or result["next_cursor"]
    return bounded


def log_page(path, req, source=None):
    lines = deque(maxlen=5000)
    truncated = any(path.with_name(path.name + suffix).exists() for suffix in (".1", ".truncated"))
    if path.exists():
        with path.open(errors="replace") as f:
            for line in f:
                if not source or f" {source} " in line:
                    text = line.rstrip()
                    truncated |= len(lines) == lines.maxlen or len(text) > 4096
                    lines.append(text[:4096])
    return dict(bounded_page(list(reversed(lines)), req), truncated=truncated)
