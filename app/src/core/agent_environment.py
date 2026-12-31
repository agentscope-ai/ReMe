"""Application-local environment for native agent runtimes."""

from datetime import timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from ..utils.timezone import default_timezone_name, resolve_timezone

if TYPE_CHECKING:
    from .application import Application


def agent_timezone(app_context: "Application | None") -> str:
    """SDKs require an IANA name even when the app explicitly uses host rules."""
    if app_context is None or not hasattr(app_context.config, "timezone"):
        return default_timezone_name()
    zone = resolve_timezone(app_context.config.timezone)
    if isinstance(zone, ZoneInfo) and zone.key:
        return zone.key
    # An unnamed UTC zone has a fixed offset. A regional zone can be at zero only in winter.
    if zone.utcoffset(None) == timedelta(0):
        return "UTC"
    raise ValueError("Cannot identify the host time zone for agents. Set timezone to an IANA name.")


def agent_environment(app_context: "Application | None") -> dict[str, str]:
    """Override TZ for child processes without changing the host or shared config."""
    environment = getattr(app_context.config, "environment", {}) if app_context else {}
    return {**environment, "TZ": agent_timezone(app_context)}
