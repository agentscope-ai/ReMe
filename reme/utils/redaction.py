"""Credential redaction shared by configuration inspection and launch inputs."""

from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_SECRET_KEYS = {
    "api_key",
    "app_secret",
    "authorization",
    "cookie",
    "password",
    "private_key",
    "proxy_authorization",
    "secret",
    "set_cookie",
    "token",
}
_SECRET_SUFFIXES = ("_access_key", "_api_key", "_password", "_private_key", "_secret", "_token")


def is_secret_field(key: str, value: Any) -> bool:
    """Recognize credential fields including conventional environment and header names."""
    name = key.lower().replace("-", "_")
    return (
        name in _SECRET_KEYS
        or name.endswith(_SECRET_SUFFIXES)
        or (name == "credential" and not isinstance(value, (dict, list)))
    )


def redact_url(value: str) -> str:
    """Redact credentials embedded in an HTTP-style URL."""
    if "://" not in value:
        return value
    try:
        parsed = urlsplit(value)
        if not parsed.scheme or not parsed.netloc:
            return value

        netloc = parsed.netloc
        if parsed.username is not None:
            host = parsed.hostname or ""
            if ":" in host:
                host = f"[{host}]"
            if parsed.port is not None:
                host = f"{host}:{parsed.port}"
            userinfo = f"{parsed.username}:***" if parsed.password is not None else "***"
            netloc = f"{userinfo}@{host}"

        pairs = parse_qsl(parsed.query, keep_blank_values=True)
        sensitive_query = any(is_secret_field(key, item) for key, item in pairs)
        if netloc == parsed.netloc and not sensitive_query:
            return value
        query = urlencode([(key, "***" if is_secret_field(key, item) else item) for key, item in pairs])
        return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))
    except ValueError:
        return "***"


def redact_config(value: Any) -> Any:
    """Return a copy suitable for configuration inspection."""
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if is_secret_field(str(key), item):
                redacted[key] = "***"
            else:
                redacted[key] = redact_config(item)
        return redacted
    if isinstance(value, list):
        return [redact_config(item) for item in value]
    if isinstance(value, str):
        return redact_url(value)
    return value
