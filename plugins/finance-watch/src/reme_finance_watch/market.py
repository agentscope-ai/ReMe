"""Stateless provider calls and a bounded working set in the ReMe inbox."""

import asyncio
import os
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from finance_mcp.components.market import binance, commodities

MINUTE = timedelta(minutes=1)
DAY = timedelta(days=1)
BTC = "BTCUSDT"


def change(last, first):
    return format((last - first) * 100 / first, "f")


async def live_btc(clock):
    bar = await binance.current_day(BTC)
    sampled = clock()
    day = bar["open_time"].astimezone(sampled.tzinfo).date()
    if day != sampled.date() or bar["closed"] or bar["symbol"] != BTC:
        raise ValueError("BTCUSDT daily candle is not for today")
    opened, close = Decimal(bar["open"]), Decimal(bar["close"])
    return {
        "kind": "btc",
        "dataset": "binance_daily",
        "symbol": BTC,
        "closed": False,
        "day": day.isoformat(),
        "sampled_at": sampled.isoformat(),
        "open": str(opened),
        "close": str(close),
        "change_pct": change(close, opened),
    }


async def minutes(at, prior):
    """Keep 1,441 consecutive closes for one exact 24-hour comparison."""
    stop = at.astimezone(UTC).replace(second=0, microsecond=0)
    start = stop - 1441 * MINUTE
    closes = prior.get("closes", [])
    if len(closes) == 1441:
        previous_stop = datetime.fromisoformat(prior["stop"])
        shift = (stop - previous_stop) // MINUTE
        closes = closes[shift:] if 0 <= shift < 1441 else []
    else:
        closes = []
    # Recheck the recent overlap for exchange corrections.
    keep = max(0, len(closes) - 5)
    rows = await binance.history(BTC, start + keep * MINUTE, stop, daily=False)
    closes = closes[:keep] + [str(row["close"]) for row in rows]
    if len(closes) != 1441:
        raise ValueError("Incomplete minute window")
    item = {
        "kind": "market",
        "dataset": "binance_1min",
        "symbol": BTC,
        "as_of": stop.isoformat(),
        "close": closes[-1],
        "change_24h_pct": change(Decimal(closes[-1]), Decimal(closes[0])),
        "change_5m_pct": change(Decimal(closes[-1]), Decimal(closes[-6])),
    }
    return item, {"stop": stop.isoformat(), "closes": closes}


async def spot(symbol):
    quote = await commodities.spot(symbol)
    return {
        "kind": "market",
        "dataset": "metals_spot",
        "symbol": symbol,
        "price": str(quote["price"]),
        "quoted_at": quote["quoted_at"].isoformat(),
        "unit": "USD/oz",
    }


class MarketSampler:
    """Retrieve dated facts on their own cadence, and live prices once per review."""

    def __init__(self, inbox, clock):
        self.inbox = inbox
        self.clock = clock
        self.at = clock()
        self.updates = {}

    async def reserve(self):
        """Count each actual history request, including retries, across restarts."""
        stamp = self.clock().timestamp()

        def admit(state):
            recent = [t for t in state.get("gold_requests", []) if stamp - t < 3600]
            if len(recent) >= 10:
                raise ValueError("Hourly metals history budget exhausted")
            state["gold_requests"] = [*recent, stamp]

        await self.inbox.update(self.inbox.state_path, admit)

    async def daily(self, dataset, symbol, prior):
        slot = self.at - timedelta(minutes=5)
        if dataset == "binance_daily":
            key = slot.date().isoformat()
        else:
            # 00:00 and 12:00 UTC are 08:00 and 20:00 in Shanghai.
            key = int(slot.timestamp()) // 43200
        if prior.get("slot") == key:
            return prior["item"]
        if dataset == "binance_daily":
            end = self.at.replace(hour=0, minute=0, second=0, microsecond=0)
            before, last = await binance.history(BTC, end - 2 * DAY, end, daily=True)
            day = last["open_time"].date()
            unit = "USDT"
        elif dataset == "wti_daily":
            rows = await commodities.wti()
            last = rows[-1]
            before = rows[-2] if len(rows) > 1 else None
            day = last["trade_date"]
            unit = "USD/barrel"
        else:
            day = self.at.astimezone(UTC).date() - DAY
            last = await commodities.daily(symbol, day, self.reserve)
            before = None
            unit = "USD/oz"
        item = {
            "kind": "market",
            "dataset": dataset,
            "symbol": symbol,
            "day": day.isoformat(),
            "unit": unit,
            **{k: str(last[k]) for k in ("open", "high", "low", "close") if k in last},
        }
        if before and before["close"] > 0:
            item["previous_close"] = str(before["close"])
            item["change_pct"] = change(last["close"], before["close"])
        self.updates[symbol] = {"slot": key, "item": item}
        return item

    async def minute_summary(self, prior):
        item, state = await minutes(self.at, prior)
        self.updates["minutes"] = state
        return item

    async def attempt(self, name, fetch):
        try:
            async with asyncio.timeout(20):
                return await fetch
        except Exception as exc:
            self.inbox.logger.warning(f"Skipping unavailable market source {name} ({type(exc).__name__})")
            return None

    async def sample(self, *, pending):
        state = (await self.inbox.state()).get("market", {})
        requests = {
            "binance_1min": self.minute_summary(state.get("minutes", {})),
            "binance_daily": self.daily("binance_daily", BTC, state.get(BTC, {})),
            "wti_daily": self.daily("wti_daily", "WTI", state.get("WTI", {})),
        }
        if os.getenv("FINANCE_METALS_ENABLED") == "1":
            for symbol in ("XAU", "XAG"):
                requests[f"{symbol}_spot"] = spot(symbol)
                if os.getenv("GOLD_API_KEY"):
                    requests[f"{symbol}_daily"] = self.daily("metals_daily", symbol, state.get(symbol, {}))
        requests["btc"] = live_btc(self.clock)
        results = await asyncio.gather(*(self.attempt(k, v) for k, v in requests.items()))
        if self.updates:
            await self.inbox.update(
                self.inbox.state_path, lambda data: data.setdefault("market", {}).update(self.updates)
            )
        items = [item for item in results if item]
        if pending or self.updates or any(item["kind"] == "btc" or item["dataset"] == "metals_spot" for item in items):
            return items
        return []
