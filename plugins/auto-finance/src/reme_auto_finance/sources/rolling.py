"""Read rolling announcements and release calendars as complete snapshots."""

import re
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from lxml import etree, html

from .http import get
from .time import SHANGHAI

# A missing interval selects the daily calendar slot.
SOURCES: dict[str, tuple[str, int | None]] = {
    "nbs": ("https://www.stats.gov.cn/sj/zxfb/rss.xml", 60),
    "fed": ("https://www.federalreserve.gov/feeds/press_monetary.xml", 10),
    "ecb": ("https://www.ecb.europa.eu/rss/press.html", 15),
    "hkma": ("https://api.hkma.gov.hk/public/press-releases?lang=sc", 30),
    "chinanews": ("https://www.chinanews.com.cn/rss/finance.xml", 10),
    "coindesk": ("https://www.coindesk.com/arc/outboundfeeds/rss/", 15),
    "nbs_calendar": ("https://www.stats.gov.cn/sj/fbrc/bnxxfb/", None),
    "fomc_calendar": ("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", None),
}


def _article(title, url, published, *, key=None, content=""):
    link = urlsplit(url)
    if not title.strip() or link.scheme not in {"http", "https"} or not link.hostname:
        raise ValueError("Invalid news article")
    return {
        "news_id": key or url,
        "title": title.strip(),
        "url": url,
        "content": content.strip(),
        "published_at": published.isoformat(),
        "time_precision": "second" if isinstance(published, datetime) else "day",
    }


def _publication_time(stamp: str) -> date:
    # A date alone cannot establish how recently the story was published.
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", stamp):
        return date.fromisoformat(stamp)
    if re.match(r"^\d{4}-", stamp):
        published = datetime.fromisoformat(stamp)
        if published.tzinfo is None:
            return published.replace(tzinfo=SHANGHAI)
    else:
        published = parsedate_to_datetime(stamp)
        if published.utcoffset() is None:
            raise ValueError("Missing RSS time zone")
    return published.astimezone(SHANGHAI)


def _rss(raw):
    root = etree.fromstring(raw, etree.XMLParser(resolve_entities=False, no_network=True))
    if root.getroottree().docinfo.doctype:
        raise ValueError("RSS must not declare a DTD")
    for item in root.findall("./channel/item"):
        stamp = item.findtext("pubDate", "").strip()
        yield _article(
            item.findtext("title", ""),
            item.findtext("link", "").strip(),
            _publication_time(stamp),
            key=item.findtext("guid", "").strip() or item.findtext("docId", "").strip(),
            content=item.findtext("description", ""),
        )


def _hkma(data):
    if data["header"]["success"] is not True:
        raise ValueError("HKMA request failed")
    for row in data["result"]["records"]:
        yield _article(row["title"], row["link"], date.fromisoformat(row["date"]))


def _schedule(source, key, title, stamp):
    return {
        "news_id": key,
        "title": title,
        "url": SOURCES[source][0],
        "scheduled_at": stamp.isoformat(),
        "time_precision": "minute" if isinstance(stamp, datetime) else "day",
        "kind": "schedule",
    }


def _nbs_calendar(page):
    match = re.search(r"(\d{4})年国家统计局主要统计信息发布日程表", page.text_content())
    if not match:
        raise ValueError("Missing NBS calendar year")
    year = int(match[1])
    for row in page.xpath("//tr"):
        cells = row.xpath("./td")
        if len(cells) != 14 or not cells[0].text_content().strip().isdigit():
            continue
        title = cells[1].text_content().strip()
        # Empty months span both rows, leaving one time cell per active month.
        months = ((i, cell) for i, cell in enumerate(cells[2:], 1) if cell.get("rowspan") != "2")
        for (month, cell), time in zip(months, row.xpath("following-sibling::tr[1]/td"), strict=True):
            hour, minute = map(int, time.text_content().strip().split(":"))
            days = re.findall(r"(\d{1,2})/", cell.text_content())
            if not title or not days:
                raise ValueError("Invalid NBS release")
            # The ordinal identifies a release even when its date changes.
            for index, day in enumerate(days):
                stamp = datetime(year, month, int(day), hour, minute, tzinfo=SHANGHAI)
                yield _schedule("nbs_calendar", f"{title}-{year}-{month}-{index}", title, stamp)


def _fomc_calendar(page):
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    for heading in page.xpath("//h4[contains(., 'FOMC Meetings')]"):
        year = int(heading.text_content().strip()[:4])
        panel = heading.getparent().getparent()
        index = 0
        for node in panel.xpath(".//*[contains(@class,'fomc-meeting__month')]"):
            value = node.xpath("string(following-sibling::*[1])").strip()
            if "notation vote" in value.lower():
                continue
            days = re.match(r"(\d+)(?:\s*[-–]\s*(\d+))?", value)
            if not days:
                raise ValueError("Invalid FOMC meeting date")
            # Keep the decision day in the US calendar, including cross-month meetings.
            month = node.text_content().split("/")[-1].strip()[:3]
            stamp = date(year, months.index(month) + 1, int(days[2] or days[1]))
            yield _schedule("fomc_calendar", f"fomc-{year}-{index}", "FOMC meeting: final day", stamp)
            index += 1


async def download(source: str) -> list[dict]:
    url, _ = SOURCES[source]
    if source == "hkma":
        rows = _hkma(await get(url))
    else:
        raw = await get(url, raw=True, follow_redirects=True)
        if source.endswith("_calendar"):
            page = html.fromstring(raw.decode("utf-8-sig"))
            rows = _nbs_calendar(page) if source == "nbs_calendar" else _fomc_calendar(page)
        else:
            rows = _rss(raw)
    snapshot = {row["news_id"]: row for row in rows}
    if not snapshot:
        raise ValueError(f"Empty feed: {source}")
    return list(snapshot.values())
