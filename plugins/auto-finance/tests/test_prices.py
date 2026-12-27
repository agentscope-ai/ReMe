"""Use synthetic exchange and commodity responses, including failed requests."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock

import httpx
import pytest
from reme_auto_finance.sources import prices
from reme_auto_finance.sources.time import SHANGHAI

pytestmark = pytest.mark.asyncio
DAY = datetime(2025, 1, 4, tzinfo=SHANGHAI)
STAMP = int(DAY.timestamp()) * 1000
CLOSE = "97.123456789012345678"


def candle(stamp, duration=60_000, *, close=CLOSE):
    return [stamp, "96.00", "98", "95", close, "0", stamp + duration - 1, "0", 0, "0", "0", "0"]


@pytest.fixture
def get(monkeypatch):
    request = AsyncMock()
    monkeypatch.setattr(prices, "get", request)
    monkeypatch.setattr(prices, "now", lambda: DAY + timedelta(minutes=1))
    return request


async def test_btc_live_and_closed_days_use_shanghai_midnight(get):
    get.return_value = [candle(STAMP, 86_400_000)]
    live = await prices.current_day()
    assert live["open_time"] == DAY
    assert str(live["open"]) == "96.00"
    assert live["close"] == Decimal(CLOSE)
    assert get.await_args.kwargs["params"] == {"symbol": "BTCUSDT", "interval": "1d", "timeZone": "8", "limit": 1}
    yesterday = DAY - timedelta(days=1)
    get.return_value = [candle(STAMP - 86_400_000, 86_400_000)]
    with pytest.raises(ValueError):
        await prices.current_day()
    bars = await prices.history(yesterday, DAY, daily=True)
    assert bars == [{"open_time": yesterday, "open": 96, "high": 98, "low": 95, "close": Decimal(CLOSE)}]
    assert get.await_args.kwargs["params"]["timeZone"] == "8"
    with pytest.raises(ValueError):
        await prices.history(DAY, DAY + timedelta(days=1), daily=True)
    with pytest.raises(ValueError):
        await prices.history(yesterday + timedelta(minutes=1), DAY, daily=True)
    assert get.await_count == 3


async def test_btc_minute_window_checks_the_second_page(get):
    def page(url, *, params):
        assert params["symbol"] == "BTCUSDT" and params["interval"] == "1m"
        assert params["endTime"] + 1 == params["startTime"] + 60_000 * params["limit"]
        return [candle(params["startTime"] + i * 60_000) for i in range(params["limit"])]

    get.side_effect = page
    start = DAY - timedelta(minutes=1441)
    bars = await prices.history(start, DAY, daily=False)
    first, second = [call.kwargs["params"] for call in get.await_args_list]
    assert first["startTime"] == int(start.timestamp()) * 1000
    assert first["limit"] == 1000 and second["limit"] == 441
    assert second["startTime"] == first["endTime"] + 1 and second["endTime"] == STAMP - 1
    assert len(bars) == 1441 and bars[-1]["close"] == Decimal(CLOSE)
    get.side_effect = [page(None, params=first), [candle(second["startTime"])] * 441]
    with pytest.raises(ValueError):
        await prices.history(start, DAY, daily=False)


@pytest.mark.parametrize(
    "rows", [[], [candle(STAMP, 59_999)], [candle(STAMP, close="NaN")], [candle(STAMP, close="99")]]
)
async def test_missing_truncated_or_invalid_btc_minute(get, rows):
    get.return_value = rows
    with pytest.raises(ValueError):
        await prices.history(DAY, DAY + timedelta(minutes=1), daily=False)


async def test_metals_use_decimal_prices_and_charge_each_attempt(monkeypatch):
    start = int(DAY.replace(tzinfo=UTC).timestamp())
    bounds = {"startTimestamp": start, "endTimestamp": start + 86399}
    quote = f'{{"symbol":"XAG","updatedAt":"2025-01-04T08:00:00+08:00","price":{CLOSE}}}'
    bar = f'{{"open":96,"high":98,"low":95,"close":{CLOSE},"startTimestamp":{start},"endTimestamp":{start + 86399}}}'
    request = AsyncMock(
        side_effect=[httpx.Response(200, text=quote), httpx.Response(429), httpx.Response(200, text=bar)]
    )
    monkeypatch.setattr(httpx.AsyncClient, "get", request)
    monkeypatch.setenv("GOLD_API_KEY", "synthetic")
    admit = AsyncMock()
    assert await prices.spot("XAG") == {"quoted_at": DAY.replace(tzinfo=UTC), "price": Decimal(CLOSE)}
    assert (await prices.daily("XAU", DAY.date(), admit))["close"] == Decimal(CLOSE)
    assert request.await_args_list[0].args[0].endswith("/price/XAG")
    assert request.await_args.args[0].endswith("/ohlc/XAU")
    assert admit.await_count == 2
    assert request.await_args.kwargs == {"params": bounds, "headers": {"x-api-key": "synthetic"}}
    admit.side_effect = ValueError("budget exhausted")
    with pytest.raises(ValueError, match="budget exhausted"):
        await prices.daily("XAG", DAY.date(), admit)
    assert request.await_count == 3


async def test_metals_reject_unknown_symbols_missing_credentials_and_wrong_dates(get, monkeypatch):
    monkeypatch.delenv("GOLD_API_KEY", raising=False)
    with pytest.raises(ValueError):
        await prices.daily("XAU", DAY.date(), AsyncMock())
    with pytest.raises(ValueError):
        await prices.spot("BTC")
    get.assert_not_awaited()
    get.return_value = {"symbol": "XAU", "price": 98, "updatedAt": "2025-01-04T00:00:00"}
    with pytest.raises(ValueError):
        await prices.spot("XAU")
    monkeypatch.setenv("GOLD_API_KEY", "synthetic")
    get.return_value = dict(startTimestamp=0, endTimestamp=86399, open=1, high=2, low=1, close=2)
    with pytest.raises(ValueError):
        await prices.daily("XAU", DAY.date(), AsyncMock())


async def test_wti_observations_keep_negative_values_and_holiday_gaps(get):
    get.return_value = b"\xef\xbb\xbfDate,Price\n2020-09-08,38.64\n2020-09-04,-1.25\n"
    assert await prices.wti() == [
        {"trade_date": date(2020, 9, 4), "close": Decimal("-1.25")},
        {"trade_date": date(2020, 9, 8), "close": Decimal("38.64")},
    ]
    for body in (b"", b"2020-09-04,NaN\n", b"2020-09-04,1\n2020-09-04,2\n"):
        get.return_value = b"Date,Price\n" + body
        with pytest.raises(ValueError):
            await prices.wti()
