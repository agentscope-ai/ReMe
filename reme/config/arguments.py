"""CLI grammar and scalar parsing."""

import json
import math
import re
from typing import Any

# Strings like "007" / "00501" must stay as strings, not be coerced to numbers
_LEADING_ZERO_RE = re.compile(r"^-?0\d")


def parse_kwargs(*args: str) -> dict:
    """Parse "key.subkey=value" strings into nested dict."""
    result: dict = {}
    for item in args:
        if item.startswith("-") or "=" not in item:
            raise ValueError(f"Expected key=value, got {item!r}")
        key_path, value_str = item.split("=", 1)
        keys = key_path.split(".")
        if not key_path or any(not key for key in keys):
            raise ValueError(f"Invalid dot notation key: {key_path!r}")
        current = result
        for key in keys[:-1]:
            if key in current and not isinstance(current[key], dict):
                raise ValueError(f"Cannot set nested key '{key_path}': '{key}' is already a value")
            current = current.setdefault(key, {})
        # Symmetric to the prefix check above: refuse scalar-over-dict overwrite
        last_key = keys[-1]
        if last_key in current and isinstance(current[last_key], dict):
            raise ValueError(f"Cannot overwrite nested dict at '{key_path}' with scalar value")
        current[last_key] = _convert_value(value_str)
    return result


def _convert_value(value_str: str) -> Any:
    """Convert string to appropriate Python type.

    Only converts "true"/"false" (case-insensitive) to boolean.
    Use JSON format (e.g., '"yes"', '"no"') to preserve these as strings.
    Leading-zero strings (e.g., "007", "00501") are kept as strings.
    "nan", "inf" and "Infinity" are kept as strings: JSON has no such numbers.
    """
    s = value_str.strip()
    lower = s.lower()

    # Handle special values (null, bool)
    if lower == "null":
        return None
    if lower == "true":
        return True
    if lower == "false":
        return False

    # Skip int/float for leading-zero strings to keep zip codes / ids intact
    if not _LEADING_ZERO_RE.match(s):
        for converter in (int, float):
            try:
                number = converter(s)
            except ValueError:
                continue
            # float() also reads "nan" and "inf", which no JSON request can carry
            return number if isinstance(number, int) or math.isfinite(number) else s

    # JSON handles lists, dicts, and explicitly-quoted strings
    try:
        return json.loads(s)
    except ValueError:
        pass

    # Fallback to original string
    return s


def parse_action(arg: str) -> str:
    """Parse and validate one top-level CLI action."""
    if not arg or arg.startswith("-") or "=" in arg:
        raise ValueError(f"First argument must be action, got: {arg}")
    return arg
