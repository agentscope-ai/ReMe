"""Resolve the process timezone from an IANA name or the host configuration."""

import os
import sys
from datetime import datetime, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

_LOCALTIME_PATHS = (Path("/etc/localtime"), Path("/usr/local/etc/localtime"))


def _timezone_from_env() -> ZoneInfo | None:
    """Validate the current process override without caching it as a host setting."""
    name = os.environ.get("TZ")
    if name is not None:
        try:
            return ZoneInfo(name)
        except (LookupError, ValueError) as error:
            raise ValueError(f"TZ must be an IANA timezone name: {name!r}") from error
    return None


def _named_system_timezone() -> ZoneInfo | None:
    """Prefer a named zone so native SDKs and Python can share the same rules."""
    configured = _timezone_from_env()
    if configured is not None:
        return configured
    from tzlocal import get_localzone_name

    try:
        name = get_localzone_name()
        return ZoneInfo(name) if name else None
    except (LookupError, OSError, ValueError):
        return None


def default_timezone_name() -> str:
    """Use the application fallback only when the timezone setting is omitted."""
    zone = _named_system_timezone()
    return zone.key if zone else "Asia/Shanghai"


def system_timezone() -> tzinfo:
    """Resolve process or host rules shared by local-time scheduling and calendar dates."""
    configured = _named_system_timezone()
    if configured is not None:
        return configured
    if sys.platform == "win32":
        from tzlocal import get_localzone

        try:
            return get_localzone()
        except (LookupError, OSError, ValueError):
            pass
    else:
        for path in _LOCALTIME_PATHS:
            try:
                with path.open("rb") as source:
                    return ZoneInfo.from_file(source)
            except (LookupError, OSError, ValueError):
                continue
    local = datetime.now().astimezone().tzinfo
    assert local is not None
    return local


def resolve_timezone(name: str | None) -> tzinfo:
    """Apply an explicit IANA name or the process's local-time rules consistently."""
    return ZoneInfo(name) if name else system_timezone()
