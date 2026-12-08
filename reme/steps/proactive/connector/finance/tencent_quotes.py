"""Collect spot gold, WTI crude oil futures, or the Nasdaq Composite from Tencent."""

from datetime import datetime
import re
from zoneinfo import ZoneInfo

import httpx

from .quotes import QuoteCollectorStep
from .....core.registry import R
from .....schema.finance import MarketQuote

_URL = "https://qt.gtimg.cn/"
_SHANGHAI = ZoneInfo("Asia/Shanghai")
_NEW_YORK = ZoneInfo("America/New_York")
_INSTRUMENTS = {
    "gold": ("hf_XAU", "XAUUSD", "XAU/USD spot gold", "USD/金衡盎司"),
    "oil": ("hf_CL", "CL", "WTI crude oil futures", "USD/桶"),
    "nasdaq": ("us.IXIC", "IXIC", "Nasdaq Composite", "点"),
}


@R.register("tencent_quotes_step")
class TencentQuotesStep(QuoteCollectorStep):
    """Collect one independently scheduled instrument from Tencent."""

    quote_model = MarketQuote

    def __init__(self, instrument: str, **kwargs):
        super().__init__(**kwargs)
        self.ticker, self.symbol, self.label, self.unit = _INSTRUMENTS[instrument]
        self.source = f"{instrument}_quotes"
        self.filename = f"{instrument}.jsonl"
        self.description = (
            f"{self.label} from Tencent. Read {self.markdown_filename} for prices, the previous-close comparison, "
            "quotation time and collection time."
        )

    def fetch_quote(self, client: httpx.Client) -> MarketQuote:
        data = self.request(client, _URL, params={"q": self.ticker})
        received_at = self.received_at()
        match = re.fullmatch(rf'v_{re.escape(self.ticker)}="([^"\r\n]*)";', data.decode("gb18030").strip())
        if not match:
            raise ValueError(f"Tencent returned no quote for {self.ticker}")

        if self.symbol == "IXIC":
            fields = match[1].split("~")
            if len(fields) < 31 or fields[2] != ".IXIC":
                raise ValueError("Tencent returned an incomplete Nasdaq Composite quote")
            price, previous_close = float(fields[3]), float(fields[4])
            quoted_at = datetime.fromisoformat(fields[30]).replace(tzinfo=_NEW_YORK)
        else:
            fields = match[1].split(",")
            if len(fields) < 13:
                raise ValueError(f"Tencent returned an incomplete quote for {self.ticker}")
            price, previous_close = float(fields[0]), float(fields[7])
            quoted_at = datetime.fromisoformat(f"{fields[12]}T{fields[6]}").replace(tzinfo=_SHANGHAI)

        if previous_close == 0:
            raise ValueError(f"Invalid previous close for {self.ticker}")
        return MarketQuote(
            symbol=self.symbol,
            price=price,
            previous_close=previous_close,
            change_percent=round((price - previous_close) / abs(previous_close) * 100, 4),
            quoted_at=quoted_at,
            collected_at=received_at,
        )

    def render_markdown(self, quote: MarketQuote) -> str:
        """Separate provider quotation and collection times in the readable snapshot."""
        zone = quote.collected_at.tzinfo
        return (
            f"# {self.label}\n\n"
            f"- 标的：{quote.symbol}\n"
            "- 来源：腾讯财经（tencent）\n"
            f"- 行情报价时间：{quote.quoted_at.astimezone(zone).isoformat()}\n"
            f"- 数据采集时间：{quote.collected_at.isoformat()}\n"
            f"- 最新价格：{quote.price} {self.unit}\n"
            f"- 比较基准：昨收 {quote.previous_close} {self.unit}\n"
            f"- 较昨收涨跌幅：{quote.change_percent:+}%\n"
        )

    @staticmethod
    def changed(quote, previous):
        return quote.quoted_at >= previous.quoted_at and (quote.price, quote.previous_close) != (
            previous.price,
            previous.previous_close,
        )
