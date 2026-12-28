"""The plugin schedules its feeds and trading days in Beijing time."""

from datetime import datetime
from zoneinfo import ZoneInfo

SHANGHAI = ZoneInfo("Asia/Shanghai")


def now():
    return datetime.now(SHANGHAI).replace(microsecond=0)
