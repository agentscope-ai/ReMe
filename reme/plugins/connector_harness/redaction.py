"""Remove common credentials before retaining partial or completed turns."""

import re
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


_SECRET = re.compile(
    r"(?i:\bBearer)[ \t]+[\w.~+/=-]{16,}|\bsk-[\w-]{16,}|\bAKIA[A-Z0-9]{16}\b",
)
_ASSIGNMENT = re.compile(
    r"""(?ix)(\b(?:[\w-]*[_-])?(?:api[_-]?key|token|secret|password|authorization|cookie)\b["']?\s*[:=]\s*)"""
    r"""("(?:\\.|[^"\\\n])*"|'[^'\n]*'|[^\s,;&}]+)""",
)
_AUTH_HEADER = re.compile(r"(?i)(\bAuthorization[ \t]*:[ \t]*(?:Basic|Bearer))[ \t]+[^\s\"',;]+")
_COOKIE_HEADER = re.compile(r"""(?im)(\b(?:Set-)?Cookie[ \t]*:[ \t]*)[^"'\r\n]+""")
_URL = re.compile(r"""https?://[^\s"'<>]+""")


def redact_text(value):
    """Mask common credentials before writing either a resource or a parsing checkpoint."""
    value = _URL.sub(lambda match: redact_url(match[0]), value)
    value = _AUTH_HEADER.sub(r"\1 ***", value)
    value = _COOKIE_HEADER.sub(r"\1***", value)
    value = _SECRET.sub("***", value)

    def mask(match):
        literal = match[2]
        quote = literal[0] if literal[0] in {"'", '"'} else ""
        return f"{match[1]}{quote}***{quote}"

    return _ASSIGNMENT.sub(mask, value)
