"""Use the in-memory finance-mcp APIs. ReMe owns scheduling and durable progress."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from finance_mcp.steps import BinanceKlinesDownloadStep, ClsNewsDownloadStep

from reme.components.connector import BaseConnector, Page

SHANGHAI = timezone(timedelta(hours=8))


def now():
    return datetime.now(SHANGHAI).replace(microsecond=0)


class ClsConnector(BaseConnector):
    async def fetch(self, request):
        end = now()
        cursor = request.cursor or {}
        since = datetime.fromisoformat(cursor["until"]) if cursor else end - timedelta(minutes=5)
        if end <= since:
            return None
        # A short overlap catches late reports and edits. Never flood the user after downtime.
        start = max(since - timedelta(minutes=2), end - timedelta(hours=1))
        rows = await ClsNewsDownloadStep.download(start=start, end=end)
        seen = dict(cursor.get("seen", {}))
        changes = [row for row in rows if seen.get(row["news_id"]) != row["modified_at"]]
        more = len(changes) > request.limit
        batch = changes[: request.limit]
        items = [{"kind": "cls", **row} for row in batch]
        if more:
            # The next unread article can share the last article's publication second.
            end = datetime.fromisoformat(changes[request.limit]["published_at"])
        recent = (end - timedelta(minutes=2)).isoformat()
        seen.update({row["news_id"]: row["modified_at"] for row in batch})
        keep = {r["news_id"]: seen[r["news_id"]] for r in rows if r["published_at"] >= recent and r["news_id"] in seen}
        if not items and end.date() != since.date():
            items.append({"kind": "cleanup"})
        return Page(items, {"until": end.isoformat(), "seen": keep})


def daily_change(opened, close):
    return (Decimal(close) / Decimal(opened) - 1) * 100


class BtcConnector(BaseConnector):
    async def fetch(self, request):
        day = now().date().isoformat()
        if request.cursor == {"day": day}:
            return None
        bar = await BinanceKlinesDownloadStep.download_daily("BTCUSDT")
        if bar["open_time"].astimezone(SHANGHAI).date().isoformat() != day:
            return None
        if abs(daily_change(bar["open"], bar["close"])) <= 5:
            return None
        body = {"kind": "btc", "day": day, "open": str(bar["open"]), "close": str(bar["close"])}
        return Page([body], {"day": day})
