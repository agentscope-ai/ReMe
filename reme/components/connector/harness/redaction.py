"""Remove common credentials before retaining partial or completed turns."""

import re

from ....schema.launch import redact_url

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
