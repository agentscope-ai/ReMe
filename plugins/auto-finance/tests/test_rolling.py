"""Exercise the eight rolling feeds with local responses only."""

from datetime import datetime
from unittest.mock import AsyncMock

import pytest
from reme_auto_finance.components.connector import FinanceConnector
from reme_auto_finance.sources import rolling
from reme_auto_finance.sources.time import SHANGHAI

pytestmark = pytest.mark.asyncio
LINK = "https://example.org/news"


@pytest.fixture
def get(monkeypatch):
    fetch = AsyncMock()
    monkeypatch.setattr(rolling, "get", fetch)
    return fetch


def rss(*titles, key="", stamp="2026-01-02T08:00:00"):
    items = "".join(
        f"<item>{key}<title>{title}</title><link>{LINK}</link><pubDate>{stamp}</pubDate>"
        "<description> Details </description></item>"
        for title in titles
    )
    return f"<rss><channel>{items}</channel></rss>".encode()


@pytest.mark.parametrize(
    "source,stamp,key,expected",
    [
        ("nbs", "2026-01-02 08:00:00", "<guid> </guid><docId>42</docId>", "42"),
        ("fed", "Thu, 01 Jan 2026 19:00:00 -0500", "<guid>article</guid><docId>42</docId>", "article"),
        ("ecb", "Fri, 02 Jan 2026 01:00:00 +0100", "", LINK),
        ("chinanews", "2026-01-02T08:00:00+08:00", "", LINK),
        ("coindesk", "2026-01-02T00:00:00Z", "", LINK),
    ],
)
async def test_rss_keeps_last_revision_and_converts_to_shanghai(get, source, stamp, key, expected):
    get.return_value = rss("First", " Revised ", key=key, stamp=stamp)
    assert await rolling.download(source) == [
        {
            "news_id": expected,
            "title": "Revised",
            "url": LINK,
            "content": "Details",
            "published_at": "2026-01-02T08:00:00+08:00",
            "time_precision": "second",
        }
    ]
    get.assert_awaited_once_with(rolling.SOURCES[source][0], raw=True, follow_redirects=True)


async def test_rss_date_only_has_no_publication_time(get):
    get.return_value = rss("Daily release", stamp="2026-01-02")
    (notice,) = await rolling.download("fed")
    assert notice["published_at"] == "2026-01-02"
    assert notice["time_precision"] == "day"


async def test_hkma_preserves_release_day(get):
    row = {"date": "2026-01-02", "title": "Release", "link": LINK}
    get.return_value = {"header": {"success": True}, "result": {"records": [row]}}
    (notice,) = await rolling.download("hkma")
    get.assert_awaited_once_with(rolling.SOURCES["hkma"][0])
    assert notice["news_id"] == LINK
    assert notice["published_at"] == row["date"] and notice["time_precision"] == "day"


async def test_nbs_rescheduling_keeps_each_release_id(get):
    empty = '<td rowspan="2"></td>'
    for day in (7, 9):
        get.return_value = f"""<html>2026年国家统计局主要统计信息发布日程表<table>
        <tr><td>1</td><td>CPI</td>{empty}<td>{day}/ 18/</td>{empty * 10}</tr>
        <tr><td>09:30</td></tr></table></html>""".encode()
        events = await rolling.download("nbs_calendar")
        assert [event["news_id"] for event in events] == ["CPI-2026-2-0", "CPI-2026-2-1"]
        assert [event["scheduled_at"] for event in events] == [
            f"2026-02-{day:02d}T09:30:00+08:00",
            "2026-02-18T09:30:00+08:00",
        ]
        assert all(event["time_precision"] == "minute" and event["kind"] == "schedule" for event in events)


async def test_fomc_keeps_the_us_decision_day_and_skips_notation_votes(get):
    get.return_value = b"""<section><div><h4>2026 FOMC Meetings</h4></div>
    <div class="fomc-meeting__month">January</div><div>4 (notation vote)</div>
    <div class="fomc-meeting__month">Jan/Feb</div><div>31-1*</div></section>"""
    (event,) = await rolling.download("fomc_calendar")
    # An unrelated vote inserted above the meeting must not change its ID.
    get.return_value = get.return_value.replace(
        b'<div class="fomc-meeting__month">January</div><div>4 (notation vote)</div>', b""
    )
    assert await rolling.download("fomc_calendar") == [event]
    assert event["scheduled_at"] == "2026-02-01" and event["time_precision"] == "day"


@pytest.mark.parametrize(
    "source,body",
    [
        ("fed", rss()),
        ("fed", rss("Test", stamp="Fri, 02 Jan 2026 08:00:00")),
        ("fed", rss("Test").replace(LINK.encode(), b"file:///test")),
        ("fed", b'<!DOCTYPE rss [<!ENTITY x SYSTEM "file:///test">]>' + rss("Test &x;")),
        ("hkma", {"header": {"success": False}}),
        ("nbs_calendar", b"<html>Missing table</html>"),
        ("fomc_calendar", b"<html>Missing panel</html>"),
    ],
)
async def test_reject_incomplete_or_unsafe_feeds(get, source, body):
    get.return_value = body
    with pytest.raises(ValueError):
        await rolling.download(source)


async def test_bad_second_item_keeps_the_checkpoint_for_retry(get):
    feed = FinanceConnector(settings={"feeds": ["fed"]})
    at = datetime(2026, 1, 2, 8, tzinfo=SHANGHAI)
    prior = {"slot": 0}
    get.side_effect = [rss("Release", ""), rss("Release")]
    assert await feed.poll("fed", prior, at, 1, []) == ([], {"slot": 0})
    items, state = await feed.poll("fed", prior, at, 1, [])
    assert items[0]["news_id"] == LINK and state["slot"] == int(at.timestamp())
