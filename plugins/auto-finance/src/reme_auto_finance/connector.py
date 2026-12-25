"""Collect news and calendar pages with independent source checkpoints."""

import asyncio
import hashlib
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from finance_mcp.components.news import cls, rolling
from finance_mcp.components.news.catalog import SOURCES

from reme.components.connector import BaseMessageConnector, Page

SHANGHAI = ZoneInfo("Asia/Shanghai")


def now():
    return datetime.now(SHANGHAI).replace(microsecond=0)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def slot(source, at, releases):
    minutes = SOURCES[source]["interval_minutes"]
    if minutes is None:
        return (at - timedelta(hours=6, minutes=5)).date().isoformat()
    if source == "nbs" and any(abs(datetime.fromisoformat(stamp) - at) <= timedelta(minutes=10) for stamp in releases):
        minutes = 5
    seconds = 60 * minutes
    return int(at.timestamp()) // seconds * seconds


def changes(source, rows, previous, at):
    """Baseline old headlines and distant meetings without flooding the first review."""
    calendar = source.endswith("_calendar")
    seen = {}
    items = []
    for row in rows:
        if calendar:
            day = row["scheduled_at"][:10]
            if not at.date().isoformat() <= day <= (at.date() + timedelta(days=7)).isoformat():
                if row["news_id"] not in previous or day < at.date().isoformat():
                    continue
        key = row["news_id"]
        digest = fingerprint(row)
        seen[key] = digest
        if previous.get(key) == digest:
            continue
        if not calendar and not previous:
            stamp = row["published_at"]
            if row["time_precision"] == "day":
                if stamp != at.date().isoformat():
                    continue
            elif datetime.fromisoformat(stamp) < at - timedelta(hours=1):
                continue
        items.append({**row, "source": source, "kind": "schedule" if calendar else "news"})
    return items, seen


class FinanceConnector(BaseMessageConnector):
    """One page and independent source checkpoints commit atomically in MessageInbox."""

    def __init__(self, *, feeds, **kwargs):
        super().__init__(**kwargs)
        self.feeds = tuple(dict.fromkeys(feeds))

    async def poll(self, source, prior, at, limit, releases):
        try:
            async with asyncio.timeout(45):
                if source == "cls":
                    start = datetime.fromisoformat(prior["start"]) if prior else at - timedelta(minutes=5)
                    page = await cls.read_changes(start=start, end=at, cursor=prior.get("position"), limit=limit)
                    items = [
                        {**row, "kind": "news", "source": "cls", "time_precision": "second"} for row in page["items"]
                    ]
                    return items, {"start": start.isoformat(), "position": page["next_cursor"]}
                due = slot(source, at, releases)
                if "slot" in prior and prior["slot"] >= due:
                    return [], prior
                rows = await rolling.download(source)
                items, seen = changes(source, rows, prior.get("seen", {}), at)
                state = {"slot": due, "seen": seen}
                if source == "nbs_calendar":
                    state["releases"] = [row["scheduled_at"] for row in rows]
                return items, state
        except Exception as exc:
            self.logger.warning(f"Skipping unavailable finance source {source} ({type(exc).__name__})")
            if source == "cls" and not prior:
                return [], {"start": (at - timedelta(minutes=5)).isoformat()}
            return [], prior

    async def fetch(self, request):
        at = now()
        cursor = request.cursor or {}
        feeds_state = cursor.get("feeds", {})
        backlog = cursor.get("backlog", [])
        if backlog:
            return Page(backlog[: request.limit], {"feeds": feeds_state, "backlog": backlog[request.limit :]})
        releases = feeds_state.get("nbs_calendar", {}).get("releases", [])
        results = await asyncio.gather(
            *(self.poll(name, feeds_state.get(name, {}), at, request.limit, releases) for name in self.feeds)
        )
        states = {}
        items = []
        for name, (batch, state) in zip(self.feeds, results, strict=True):
            states[name] = state
            items.extend(batch)
        next_cursor = {"feeds": states, "backlog": items[request.limit :]}
        if remaining := next_cursor["backlog"]:
            size = len(json.dumps(remaining, ensure_ascii=False).encode())
            oldest = min((row["published_at"] for row in remaining if row.get("published_at")), default=None)
            self.logger.info(f"Finance backlog: {len(remaining)} items, {size} bytes, earliest={oldest}")
        if next_cursor == cursor:
            return None
        return Page(items[: request.limit], next_cursor)
