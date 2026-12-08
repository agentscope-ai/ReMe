"""Collect BTC/USDT spot quotes continuously through Binance's public market-data endpoint."""

from datetime import datetime, timezone
import json

import httpx

from .quotes import QuoteCollectorStep
from .....core.registry import R
from .....schema.finance import CryptoQuote

_URL = "https://data-api.binance.vision/api/v3/ticker/24hr"


@R.register("btc_quotes_step")
class BtcQuotesStep(QuoteCollectorStep):
    """Publish changed spot statistics around the clock, including weekends."""

    source = "btc_quotes"
    filename = "btc.jsonl"
    quote_model = CryptoQuote
    description = (
        "BTC/USDT spot statistics from Binance. Read btc.md for prices in USDT, the rolling 24-hour comparison, "
        "statistics window and collection time. The window end is not a last-trade timestamp."
    )

    def fetch_quote(self, client: httpx.Client) -> CryptoQuote:
        payload = json.loads(self.request(client, _URL, params={"symbol": "BTCUSDT"}))
        if not isinstance(payload, dict) or payload.get("symbol") != "BTCUSDT":
            raise ValueError("Binance returned missing or invalid BTCUSDT statistics")
        opening = float(payload["openPrice"])
        if opening <= 0:
            raise ValueError("Invalid BTCUSDT 24-hour opening price")
        price = float(payload["lastPrice"])
        return CryptoQuote(
            price=price,
            open_24h=opening,
            change_24h_percent=round((price / opening - 1) * 100, 4),
            window_start=datetime.fromtimestamp(int(payload["openTime"]) / 1000, timezone.utc),
            window_end=datetime.fromtimestamp(int(payload["closeTime"]) / 1000, timezone.utc),
            collected_at=self.received_at(),
        )

    def render_markdown(self, quote: CryptoQuote) -> str:
        """Describe the rolling window without inventing a last-trade timestamp."""
        zone = quote.collected_at.tzinfo
        return (
            "# BTC/USDT 滚动 24 小时行情\n\n"
            f"- 标的：{quote.symbol}\n"
            "- 来源：Binance（binance）\n"
            f"- 统计开始时间：{quote.window_start.astimezone(zone).isoformat()}\n"
            f"- 统计截止时间：{quote.window_end.astimezone(zone).isoformat()}\n"
            f"- 数据采集时间：{quote.collected_at.isoformat()}\n"
            "- 最后成交时间：来源未提供\n"
            f"- 最新价格：{quote.price} USDT/BTC\n"
            f"- 比较基准：滚动 24 小时起始价 {quote.open_24h} USDT/BTC\n"
            f"- 滚动 24 小时涨跌幅：{quote.change_24h_percent:+}%\n"
        )

    @staticmethod
    def changed(quote, previous):
        return quote.window_end >= previous.window_end and (quote.price, quote.open_24h) != (
            previous.price,
            previous.open_24h,
        )
