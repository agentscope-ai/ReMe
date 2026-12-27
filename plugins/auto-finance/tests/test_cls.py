"""Check CLS wire formats and incremental delivery with synthetic telegraphs."""

from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from reme_auto_finance.sources import cls
from reme_auto_finance.sources.time import SHANGHAI

pytestmark = pytest.mark.asyncio
START = datetime(2026, 6, 1, 12, tzinfo=SHANGHAI)
END = START + timedelta(minutes=5)
STAMP = int(START.timestamp())


def page(*rows):
    return {"errno": 0, "data": {"roll_data": list(rows)}}


def story(key, seconds=0, **fields):
    return {"id": key, "ctime": STAMP + seconds, "title": "News", **fields}


async def test_download_follows_pages_and_keeps_latest_revision(monkeypatch):
    first = page(story(9, 300), story(8, 120), story(7, 60))
    second = page(
        story("007", 60, title="<b>A</b>", brief="Q &amp; A", modified_time=STAMP + 90),
        story(6, 0),
        story(5, -1),
    )
    get = AsyncMock(side_effect=[first, second])
    monkeypatch.setattr(cls, "get", get)
    monkeypatch.setattr(cls.asyncio, "sleep", AsyncMock())
    items = await cls.download(start=START, end=END)
    assert [call.kwargs["params"]["last_time"] for call in get.await_args_list] == [STAMP + 300, STAMP + 60]
    assert [item["news_id"] for item in items] == ["6", "7", "8"]
    assert items[1] == {
        "news_id": "7",
        "published_at": "2026-06-01T12:01:00+08:00",
        "modified_at": "2026-06-01T12:01:30+08:00",
        "title": "A",
        "content": "Q & A",
        "url": "https://www.cls.cn/detail/7",
    }


@pytest.mark.parametrize(
    "payload",
    [{"errno": 1}, page(), page(story(1, 300)), page(story(True)), page(story(1.5)), page(story(1, title=" "))],
)
async def test_invalid_or_stalled_pages_do_not_advance_the_cursor(monkeypatch, payload):
    monkeypatch.setattr(cls, "get", AsyncMock(return_value=payload))
    with pytest.raises(ValueError):
        await cls.read_changes(start=START, end=END)


@pytest.mark.parametrize("modified", [STAMP, STAMP - 1])
async def test_same_second_page_boundary_and_revision(monkeypatch, modified):
    get = AsyncMock(return_value=page(story(2), story(1, modified_time=modified)))
    monkeypatch.setattr(cls, "get", get)
    first = await cls.read_changes(start=START, end=START + timedelta(seconds=30), limit=1)
    cursor = first["next_cursor"]
    assert cursor["from"] == cursor["until"] == START.isoformat()
    assert list(cursor["seen"]) == ["1"]
    resumed = await cls.read_changes(start=START, end=START + timedelta(minutes=1), cursor=cursor, limit=1)
    assert [item["news_id"] for item in resumed["items"]] == ["2"]
    get.return_value = page(story(2), story(1, modified_time=STAMP + 1))
    revised = await cls.read_changes(start=START, end=END, cursor=resumed["next_cursor"])
    assert [item["news_id"] for item in revised["items"]] == ["1"]
    assert cursor["seen"] == {"1": START.isoformat()}
    assert revised["next_cursor"] == {
        "from": (END - timedelta(minutes=2)).isoformat(),
        "until": END.isoformat(),
        "seen": {},
    }


async def test_overlap_replays_only_new_versions_and_bounds_catch_up(monkeypatch):
    get = AsyncMock(return_value=page(story(1, 240), story(9, -1)))
    monkeypatch.setattr(cls, "get", get)
    initial = await cls.read_changes(start=START, end=END)
    cursor = initial["next_cursor"]
    assert [row["news_id"] for row in initial["items"]] == ["1"]
    assert await cls.read_changes(start=START, end=END, cursor=cursor) == {"items": [], "next_cursor": cursor}
    assert get.await_count == 1
    get.return_value = page(story(2, 250), story(1, 240), story(9, -1))
    resumed = await cls.read_changes(start=START, end=END + timedelta(hours=6), cursor=cursor)
    assert [row["news_id"] for row in resumed["items"]] == ["2"]
    assert resumed["next_cursor"]["until"] == (END + timedelta(hours=1)).isoformat()


async def test_invalid_checkpoints_fail_before_fetching(monkeypatch):
    get = AsyncMock()
    monkeypatch.setattr(cls, "get", get)
    for cursor in ({}, {"from": START.isoformat(), "until": END.isoformat(), "seen": {}}):
        with pytest.raises(ValueError, match="cursor"):
            await cls.read_changes(start=START, end=END, cursor=cursor)
    with pytest.raises(ValueError, match="positive"):
        await cls.read_changes(start=START, end=END, limit=0)
    with pytest.raises(ValueError, match="timezone"):
        await cls.read_changes(start=START, end=END.replace(tzinfo=None))
    get.assert_not_awaited()


async def test_temporary_omission_does_not_redeliver_a_story(monkeypatch):
    story_page = page(story(8, 265), story(7, -1))
    revised_page = page(story(8, 265, modified_time=STAMP + 350), story(7, -1))
    get = AsyncMock(side_effect=[story_page, page(story(7)), story_page, revised_page])
    monkeypatch.setattr(cls, "get", get)
    cursor = None
    for offset, expected in [(0, ["8"]), (15, []), (30, []), (60, ["8"])]:
        result = await cls.read_changes(start=START, end=END + timedelta(seconds=offset), cursor=cursor)
        cursor = result["next_cursor"]
        assert [item["news_id"] for item in result["items"]] == expected
