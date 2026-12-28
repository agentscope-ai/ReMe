"""Collect news and calendar pages with independent source checkpoints."""

import asyncio
import hashlib
import json
from datetime import datetime, timedelta

from pydantic import field_validator

from reme.app import register
from reme.plugins.context.components.connector import (
    BaseMessageConnector,
    MessageSettings,
)
from reme.plugins.context.schema.message import Page

from ..sources import cls, rolling
from ..sources.time import now


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def slot(source, at, releases):
    _, minutes = rolling.SOURCES[source]
    if minutes is None:
        return (at - timedelta(hours=6, minutes=5)).date().isoformat()
    if source == "nbs" and any(abs(datetime.fromisoformat(stamp) - at) <= timedelta(minutes=10) for stamp in releases):
        minutes = 5
    seconds = 60 * minutes
    return int(at.timestamp()) // seconds * seconds


def changes(source, rows, prior, at):
    """Merge only observed IDs. The inbox commits this candidate with the page and backlog."""
    calendar = source.endswith("_calendar")
    today = at.date().isoformat()
    horizon = (at.date() + timedelta(days=7)).isoformat()
    since = at - timedelta(hours=1)
    seen = prior.get("seen", {}).copy()
    dates = prior.get("dates", {}).copy()
    items = []
    for row in rows:
        key = row["news_id"]
        if calendar:
            day = row["scheduled_at"][:10]
            if day < today or (day > horizon and key not in seen):
                continue
            dates[key] = row["scheduled_at"]
        else:
            # Preserve the source's precision when recording the last observation.
            dates[key] = today if row["time_precision"] == "day" else at.isoformat()
        digest = fingerprint(row)
        if seen.get(key) == digest:
            continue
        seen[key] = digest
        if not calendar and not prior.get("seen"):
            published = row["published_at"]
            if row["time_precision"] == "day":
                if published != today:
                    continue
            elif datetime.fromisoformat(published) < since:
                continue
        items.append({**row, "source": source, "kind": "schedule" if calendar else "news"})

    for key, stamp in list(dates.items()):
        if stamp < (today if calendar or "T" not in stamp else since.isoformat()):
            del seen[key], dates[key]
    # MessageInbox enforces the file budget on the encoded cursor, backlog and queued items together.
    state = {"seen": seen, "dates": dates}
    if source == "nbs_calendar":
        state["releases"] = list(dates.values())
    return items, state


class FinanceSettings(MessageSettings):
    feeds: list[str]

    @field_validator("feeds")
    @classmethod
    def known_feeds(cls, feeds):
        for source in feeds:
            if source != "cls" and source not in rolling.SOURCES:
                raise ValueError(f"Unknown finance source: {source}")
        return list(dict.fromkeys(feeds))


@register("finance_sources")
class FinanceConnector(BaseMessageConnector):
    """One page and independent source checkpoints commit atomically in MessageInbox."""

    settings_model = FinanceSettings

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.feeds = tuple(self.settings.feeds)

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
                items, state = changes(source, rows, prior, at)
                state["slot"] = due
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
        states = feeds_state.copy()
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
