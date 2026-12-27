"""Fetch the BTC, oil and precious metal prices used by Auto Finance."""

import csv
import io
import os
from datetime import UTC, date, datetime, time
from decimal import Decimal, InvalidOperation

from .http import get
from .time import SHANGHAI, now

BTC = "BTCUSDT"
_BINANCE = "https://data-api.binance.vision/api/v3/klines"
_GOLD = "https://api.gold-api.com"
_WTI = "https://datahub.io/core/oil-prices/_r/-/data/wti-daily.csv"
_DAY_MS = 86_400_000
_MINUTE_MS = 60_000


def _price(value):
    try:
        price = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("Invalid price") from None
    if not price.is_finite():
        raise ValueError("Nonfinite price")
    return price


def _ohlc(values):
    opened, high, low, close = map(_price, values)
    if not (0 < low <= opened <= high and low <= close <= high):
        raise ValueError("Invalid price range")
    return {"open": opened, "high": high, "low": low, "close": close}


def _candle(row, stamp, duration):
    if not isinstance(row, list) or len(row) != 12 or type(row[0]) is not int or type(row[6]) is not int:
        raise ValueError("Invalid BTC candle")
    if row[0] != stamp or row[6] != stamp + duration - 1:
        raise ValueError("Incomplete BTC candle")
    return _ohlc(row[1:5])


async def current_day():
    """Read the live close of the current Shanghai day."""
    rows = await get(_BINANCE, params={"symbol": BTC, "interval": "1d", "timeZone": "8", "limit": 1})
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("Missing live BTC candle")
    midnight = now().replace(hour=0, minute=0, second=0, microsecond=0)
    bar = _candle(rows[0], int(midnight.timestamp()) * 1000, _DAY_MS)
    return {"open_time": midnight, "open": bar["open"], "close": bar["close"]}


async def history(start, stop, *, daily):
    """Require every closed candle in [start, stop), including across page boundaries."""
    zone = SHANGHAI if daily else UTC
    duration = _DAY_MS if daily else _MINUTE_MS
    for bound in (start, stop):
        if bound.utcoffset() is None:
            raise ValueError("Expected timezone-aware bounds")
        local = bound.astimezone(zone)
        if local.second or local.microsecond or (daily and (local.hour or local.minute)):
            raise ValueError("Expected whole minutes or Shanghai midnight")
    first, end = int(start.timestamp()) * 1000, int(stop.timestamp()) * 1000
    if first >= end or stop > now():
        raise ValueError("Expected a nonempty range of closed candles")

    interval = {"interval": "1d", "timeZone": "8"} if daily else {"interval": "1m"}
    bars = []
    for cursor in range(first, end, 1000 * duration):
        count = min(1000, (end - cursor) // duration)
        params = dict(symbol=BTC, startTime=cursor, endTime=cursor + count * duration - 1, limit=count, **interval)
        rows = await get(_BINANCE, params=params)
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError("Incomplete BTC history")
        for i, row in enumerate(rows):
            stamp = cursor + i * duration
            bar = _candle(row, stamp, duration)
            if daily:
                bar["open_time"] = datetime.fromtimestamp(stamp // 1000, zone)
            bars.append(bar if daily else {"close": bar["close"]})
    return bars


def _metal(symbol):
    if symbol not in ("XAU", "XAG"):
        raise ValueError("Expected XAU or XAG")


async def spot(symbol):
    _metal(symbol)
    quote = await get(f"{_GOLD}/price/{symbol}", parse_float=Decimal)
    if not isinstance(quote, dict) or quote.get("symbol") != symbol or not isinstance(quote.get("updatedAt"), str):
        raise ValueError("Invalid metal quote")
    stamp = datetime.fromisoformat(quote["updatedAt"])
    price = _price(quote.get("price"))
    if stamp.utcoffset() is None or price <= 0:
        raise ValueError("Invalid metal quote")
    return {"quoted_at": stamp.astimezone(UTC), "price": price}


async def daily(symbol, day, admit):
    """Gold API timestamps cover one full UTC day, including its last second."""
    _metal(symbol)
    token = os.getenv("GOLD_API_KEY")
    if not token:
        raise ValueError("GOLD_API_KEY is required")
    start = int(datetime.combine(day, time.min, UTC).timestamp())
    bounds = {"startTimestamp": start, "endTimestamp": start + 86399}
    data = await get(
        f"{_GOLD}/ohlc/{symbol}",
        params=bounds,
        headers={"x-api-key": token},
        before_attempt=admit,
        parse_float=Decimal,
    )
    if (
        not isinstance(data, dict)
        or data.get("symbol", symbol) != symbol
        or any(data.get(k) != v for k, v in bounds.items())
    ):
        raise ValueError("Unexpected metal price window")
    return {"trade_date": day, **_ohlc(data.get(key) for key in ("open", "high", "low", "close"))}


async def wti():
    """WTI can be negative. Keep observation dates across holidays."""
    raw = await get(_WTI, raw=True, follow_redirects=True)
    prices = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        day = date.fromisoformat(row.get("Date") or "")
        if day in prices:
            raise ValueError("Duplicate WTI date")
        prices[day] = _price(row.get("Price"))
    if not prices:
        raise ValueError("Missing WTI prices")
    return [{"trade_date": day, "close": prices[day]} for day in sorted(prices)]
