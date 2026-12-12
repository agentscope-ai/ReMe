"""CLI grammar and scalar parsing shared with environment expansion."""

import json
import math
import re
from typing import Any

# Strings like "007" / "00501" must stay as strings, not be coerced to numbers
_LEADING_ZERO_RE = re.compile(r"^-?0\d")


def parse_dot_notation(dot_list: list[str]) -> dict:
    """Parse "key.subkey=value" strings into nested dict."""
    result: dict = {}
    for item in dot_list:
        if "=" not in item:
            raise ValueError(f"Invalid dot notation format (missing '='): {item}")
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
    if lower in ("none", "null"):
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


def _strip_arg_dashes(arg: str) -> str:
    """Strip a single leading `--` or `-` prefix (not all leading dashes)."""
    if arg.startswith("--"):
        return arg[2:]
    if arg.startswith("-"):
        return arg[1:]
    return arg


def parse_action(arg: str) -> str:
    """Parse and validate one top-level CLI action."""
    action = _strip_arg_dashes(arg)
    if "=" in action:
        raise ValueError(f"First argument must be action, got: {arg}")
    return action


def parse_kwargs(*args: str) -> dict:
    """Parse application-style ``key=value`` CLI arguments."""
    kvs: list[str] = []
    for raw in args:
        arg = _strip_arg_dashes(raw)
        if "=" in arg:
            kvs.append(arg)
        else:
            raise ValueError(f"Invalid argument format (expected key=value): {raw}")

    return parse_dot_notation(kvs) if kvs else {}


def parse_args(*args: str) -> tuple[str, dict]:
    """Parse an application CLI action followed by ``key=value`` arguments.

    Usage: reme app config=paw.yaml service.name=test
    Returns: (action, parsed_kv_dict)
    """
    if not args:
        raise ValueError("No arguments provided")

    return parse_action(args[0]), parse_kwargs(*args[1:])
