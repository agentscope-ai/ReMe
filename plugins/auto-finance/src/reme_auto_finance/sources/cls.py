"""Read CLS telegraphs in publication order and checkpoint delivered revisions."""

import asyncio
import hashlib
import re
from datetime import datetime, timedelta
from html import unescape
from operator import itemgetter

from .http import get
from .time import SHANGHAI

URL = "https://www.cls.cn/v1/roll/get_roll_list"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.cls.cn/telegraph"}
OVERLAP = timedelta(minutes=2)


def _params(stamp):
    params = {
        "refresh_type": 1,
        "rn": 50,
        "last_time": stamp,
        "app": "CailianpressWeb",
        "os": "web",
        "sv": "8.7.9",
    }
    query = "&".join(f"{key}={params[key]}" for key in sorted(params))
    digest = hashlib.sha1(query.encode(), usedforsecurity=False).hexdigest()
    params["sign"] = hashlib.md5(digest.encode(), usedforsecurity=False).hexdigest()
    return params


def _number(value):
    # Coercing booleans or decimal fractions to integers merges unrelated articles.
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid CLS identifier or timestamp")
    return value


def _text(value):
    return " ".join(unescape(re.sub(r"</?[a-zA-Z][^>]*>", " ", value or "")).split())


def _article(row, stamp):
    key = str(_number(row["id"]))
    title = _text(row.get("title"))
    content = _text(row.get("content") or row.get("brief")) or title
    if not content:
        raise ValueError("Empty CLS article")
    modified = _number(row.get("modified_time") or stamp)
    return {
        "news_id": key,
        "published_at": datetime.fromtimestamp(stamp, SHANGHAI).isoformat(),
        "modified_at": datetime.fromtimestamp(modified, SHANGHAI).isoformat(),
        "title": title,
        "content": content,
        "url": f"https://www.cls.cn/detail/{key}",
    }


async def download(*, start: datetime, end: datetime) -> list[dict]:
    """Read the entire half-open interval before allowing its checkpoint to advance."""
    first, stop = int(start.timestamp()), int(end.timestamp())
    before = stop
    articles = {}
    while before > first:
        payload = await get(URL, headers=HEADERS, params=_params(before))
        if not isinstance(payload, dict) or payload.get("errno") != 0:
            raise ValueError("CLS request failed")
        data = payload.get("data")
        rows = data.get("roll_data") if isinstance(data, dict) else None
        if not isinstance(rows, list) or not rows:
            raise ValueError("Incomplete CLS page")
        oldest = before
        for row in rows:
            stamp = _number(row["ctime"])
            oldest = min(oldest, stamp)
            if first <= stamp < stop:
                article = _article(row, stamp)
                key = article["news_id"]
                if key not in articles or article["modified_at"] > articles[key]["modified_at"]:
                    articles[key] = article
        if oldest >= before:
            raise ValueError("Stalled CLS page")
        before = oldest
        if before > first:
            await asyncio.sleep(1)
    return sorted(articles.values(), key=itemgetter("published_at", "news_id"))


async def read_changes(*, start: datetime, end: datetime, cursor: dict | None = None, limit: int = 20) -> dict:
    """Return a candidate checkpoint. The inbox commits it with the delivered items."""
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive page size")
    lower = since = start
    seen = {}
    if cursor is not None:
        try:
            lower = datetime.fromisoformat(cursor["from"])
            since = datetime.fromisoformat(cursor["until"])
            seen = cursor["seen"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid CLS cursor") from exc
        if not isinstance(seen, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in seen.items()):
            raise ValueError("Invalid CLS cursor")
    if any(bound.utcoffset() is None for bound in (start, lower, since, end)):
        raise ValueError("Expected timezone-aware datetimes")
    if lower > since or since - lower > OVERLAP:
        raise ValueError("Invalid CLS cursor window")
    if end <= since:
        if cursor is None:
            raise ValueError("Expected start before end")
        return {"items": [], "next_cursor": cursor}

    end = min(end, since + timedelta(hours=1))
    rows = await download(start=lower, end=end)
    changes = [row for row in rows if row["modified_at"] > seen.get(row["news_id"], "")]
    batch = changes[:limit]
    if len(changes) > limit:
        # Resume at the first unread story, including any stories in the same second.
        end = max(since, datetime.fromisoformat(changes[limit]["published_at"]))
    lower = max(lower, end - OVERLAP)
    # Pre-publication edits belong to the first published revision.
    delivered = seen | {row["news_id"]: max(row["published_at"], row["modified_at"]) for row in batch}
    # Keep recent revisions even if the feed omits them for one poll.
    keep = {key: stamp for key, stamp in delivered.items() if datetime.fromisoformat(stamp) >= lower}
    return {"items": batch, "next_cursor": {"from": lower.isoformat(), "until": end.isoformat(), "seen": keep}}
