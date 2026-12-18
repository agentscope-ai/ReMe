"""Keep unread news durable and attach one current daily candle per review."""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from finance_mcp.steps import BinanceKlinesDownloadStep, ClsNewsDownloadStep

from reme.components.connector import BaseConnector, Page
from reme.components.inbox import MessageInbox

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
        # Scan forward after downtime. Never jump over unread news to reach the latest window.
        start = since - timedelta(minutes=2) if cursor else since
        end = min(end, since + timedelta(hours=1))
        try:
            async with asyncio.timeout(50):
                rows = await ClsNewsDownloadStep.download(start=start, end=end)
        except Exception:
            self.logger.exception("CLS download failed, keeping the cursor for the next review")
            return None if cursor else Page([], {"until": since.isoformat(), "seen": {}})

        seen = dict(cursor.get("seen", {}))
        changes = [row for row in rows if seen.get(row["news_id"]) != row["modified_at"]]
        batch = changes[: request.limit]
        if len(changes) > request.limit:
            # The next unread article can share the last article's publication second.
            # Late arrivals in the overlap must not reopen already consumed history.
            end = max(since, datetime.fromisoformat(changes[request.limit]["published_at"]))
        recent = (end - timedelta(minutes=2)).isoformat()
        seen.update({row["news_id"]: row["modified_at"] for row in batch})
        keep = {r["news_id"]: seen[r["news_id"]] for r in rows if r["published_at"] >= recent and r["news_id"] in seen}
        return Page([{"kind": "cls", **row} for row in batch], {"until": end.isoformat(), "seen": keep})


async def current_btc():
    bar = await BinanceKlinesDownloadStep.download_daily("BTCUSDT")
    sampled = now()
    day = bar["open_time"].astimezone(SHANGHAI).date()
    if day != sampled.date():
        raise ValueError("BTCUSDT daily candle is not for today")
    opened, close = Decimal(bar["open"]), Decimal(bar["close"])
    return {
        "kind": "btc",
        "symbol": "BTCUSDT",
        "day": day.isoformat(),
        "sampled_at": sampled.isoformat(),
        "open": str(opened),
        "close": str(close),
        "change_pct": format((close - opened) * 100 / opened, "f"),
    }


@dataclass(frozen=True)
class FinanceBatch:
    news: list
    as_of: datetime
    btc: dict | None


class FinanceInbox(MessageInbox):
    """The news page survives retries. A quote is frozen only for the current run."""

    async def take(self, *, match_project=None):
        news = await super().take(match_project=match_project)
        if not self.control.enabled or self.control.running:
            return None
        try:
            async with asyncio.timeout(15):
                btc = await current_btc()
        except Exception:
            self.logger.exception("BTCUSDT download failed, continuing with unread news")
            btc = None
        return FinanceBatch(news, now(), btc) if news or btc else None

    async def read_items(self, batch):
        items = await super().read_items(batch.news)
        for item in items:
            if item["kind"] == "cls":
                published = datetime.fromisoformat(item["published_at"])
                item["age_seconds"] = int((batch.as_of - published).total_seconds())
        if batch.btc:
            items.append(batch.btc)
        return items

    async def ack(self, batch):
        if batch.news:
            await super().ack(batch.news)
