"""Collect bounded news pages and sample market context via the host's inbox."""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from finance_mcp.components.news import cls, rolling
from finance_mcp.components.news.catalog import SOURCES

from reme.components.connector import BaseConnector, Page
from reme.components.inbox import MessageInbox

from .market import MarketSampler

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


class FinanceConnector(BaseConnector):
    """One page and independent source checkpoints commit atomically in MessageInbox."""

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
            *(self.poll(name, feeds_state.get(name, {}), at, request.limit, releases) for name in SOURCES)
        )
        states = {}
        items = []
        for name, (batch, state) in zip(SOURCES, results, strict=True):
            states[name] = state
            items.extend(batch)
        next_cursor = {"feeds": states, "backlog": items[request.limit :]}
        if next_cursor == cursor:
            return None
        return Page(items[: request.limit], next_cursor)


@dataclass(frozen=True)
class FinanceBatch:
    refs: list
    as_of: datetime
    quotes: list


class FinanceInbox(MessageInbox):
    """Retry pending news with fresh context. All durable state uses the configured FileSystem."""

    async def _start(self):
        await super()._start()
        await self.update(self.state_path, self._upgrade_cls)

    @staticmethod
    def _upgrade_cls(state):
        """Move the old connector's checkpoint and unread page together before polling."""
        cursors = state.get("cursors", {})
        if "finance_cls" not in cursors or "finance_sources" in cursors:
            return
        previous = cursors.pop("finance_cls")
        start = datetime.fromisoformat(previous["until"]) - timedelta(minutes=2)
        position = {**previous, "from": start.isoformat()}
        cursors["finance_sources"] = {"feeds": {"cls": {"start": start.isoformat(), "position": position}}}
        pages = state.get("pages", {})
        if "finance_cls" in pages:
            pages["finance_sources"] = pages.pop("finance_cls")
            for item in pages["finance_sources"]:
                item.update(kind="news", source="cls", time_precision="second")
            for ref in state["ready"]:
                if isinstance(ref, dict) and ref["source"] == "finance_cls":
                    ref["source"] = "finance_sources"

    async def take(self, *, match_project=None):
        refs = await super().take(match_project=match_project)
        if not self.control.enabled or self.control.running:
            return None
        quotes = await MarketSampler(self, now).sample(pending=bool(refs))
        return FinanceBatch(refs, now(), quotes) if refs or quotes else None

    async def read_items(self, batch):
        items = await super().read_items(batch.refs)
        for item in items:
            if item["kind"] == "news":
                stamp = datetime.fromisoformat(item["published_at"])
                item["age_seconds"] = (
                    int((batch.as_of - stamp).total_seconds()) if stamp.utcoffset() is not None else None
                )
        return [*items, *batch.quotes]

    async def ack(self, batch):
        if batch.refs:
            await super().ack(batch.refs)
