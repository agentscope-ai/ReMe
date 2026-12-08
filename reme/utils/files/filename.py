"""Portable filename-component validation shared by schemas and file operations."""

import re

from ...constants import WINDOWS_RESERVED_DEVICE_NAMES

_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


# pylint: disable=too-many-return-statements
def validate_filename_component(name: str, *, kind: str = "filename") -> str | None:
    """Return an error message, or ``None`` for a safe Windows, macOS and Linux name."""
    if not name:
        return f"{kind} is required"
    if name in (".", ".."):
        return f"{kind} cannot be '.' or '..': {name!r}"
    if name != name.strip():
        return f"{kind} cannot have leading or trailing whitespace: {name!r}"
    if _INVALID_CHARS.search(name):
        return f'{kind} contains invalid characters (one of < > : " / \\ | ? * or a control char): {name!r}'
    if name.endswith("."):
        return f"{kind} cannot end with '.': {name!r}"
    if name.split(".", 1)[0].rstrip(" ").upper() in WINDOWS_RESERVED_DEVICE_NAMES:
        return f"{kind} is a Windows-reserved device name: {name!r}"
    return None
