"""Read dotenv files and expand configuration placeholders."""

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .arguments import _convert_value

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?}")


class UndefinedEnvironmentVariableError(ValueError):
    """A configuration placeholder has no environment value or fallback."""


def _repl(m: re.Match, environment: Mapping[str, str]) -> str:
    name: str = m.group(1)
    # group(2) is None when the placeholder has no `:-default` part
    default: str | None = m.group(2)
    v = environment.get(name)
    if v is None:
        if default is not None:
            return default
        raise UndefinedEnvironmentVariableError(f"Config references undefined env var: {name}")
    return v


def expand_env_vars(value: Any, *, defer_undefined: bool = False, environment: Mapping[str, str] | None = None) -> Any:
    """Expand placeholders, optionally keeping undefined-variable errors as values for merging."""
    if environment is None:
        environment = os.environ
    if isinstance(value, str):
        try:
            expanded = _ENV_VAR_RE.sub(lambda match: _repl(match, environment), value)
        except UndefinedEnvironmentVariableError as error:
            if defer_undefined:
                return error
            raise
        return _convert_value(expanded) if expanded != value else value
    if isinstance(value, dict):
        return {
            k: expand_env_vars(v, defer_undefined=defer_undefined, environment=environment) for k, v in value.items()
        }
    if isinstance(value, list):
        return [expand_env_vars(v, defer_undefined=defer_undefined, environment=environment) for v in value]
    return value


_LOADED = False
_LOADED_VALUES: dict[str, str] = {}


def parse_env_file(path: str | Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE env file and return a key/value dict."""
    path = Path(path)
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        values[key] = value.strip().strip("'\"")
    return values


def _load_values(values: dict[str, str], *, override: bool) -> dict[str, str]:
    for key, value in values.items():
        if override or key not in os.environ:
            os.environ[key] = value
    return {key: os.environ[key] for key in values}


def load_env(path: str | Path | None = None, *, override: bool = False) -> dict[str, str]:
    """Load .env from the given path or search cwd and up to 5 parents, preserving shell values by default.

    Returns the effective values for keys declared in the file. Repeated calls without
    an explicit path are idempotent and return the values loaded by the first
    successful call.
    """
    global _LOADED
    global _LOADED_VALUES
    if path is None and _LOADED:
        return dict(_LOADED_VALUES)

    if path:
        path = Path(path)
        if path.exists():
            return _load_values(parse_env_file(path), override=override)
        return {}

    for directory in [Path.cwd(), *Path.cwd().parents[:5]]:
        env_path = directory / ".env"
        if env_path.exists():
            _LOADED_VALUES = _load_values(parse_env_file(env_path), override=override)
            _LOADED = True
            return dict(_LOADED_VALUES)
    return {}
