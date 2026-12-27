"""A connector fetches one page from its last committed cursor."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FetchRequest:
    cursor: dict | None
    limit: int


@dataclass(frozen=True)
class Page:
    items: list[dict]
    next_cursor: dict
