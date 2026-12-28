"""CLI launch environment. Importing reme.app never reads or changes the environment."""

import os
import re
from contextlib import contextmanager
from pathlib import Path

from ..schema import FlowError


def _assignment(line):
    key, sep, value = line.removeprefix("export ").partition("=")
    key = key.strip()
    if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or "\0" in value:
        return None
    value = value.strip()
    if value.startswith(('"', "'")):
        value, closing, tail = value[1:].partition(value[0])
        if not closing or (tail.strip() and not tail.lstrip().startswith("#")):
            return None
    else:
        value = re.split(r"\s+#", value, maxsplit=1)[0]
    return key, value


def _read(path: Path, *, optional=False) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        if optional:
            return {}
        raise FlowError("invalid_config", f"Missing environment file: {path}") from None
    except (OSError, UnicodeError):
        raise FlowError("invalid_config", f"Cannot read environment file: {path}") from None
    values = {}
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pair = _assignment(line)
        if pair is None:
            raise FlowError("invalid_config", f"{path}: invalid assignment on line {number}")
        name, value = pair
        values[name] = value
    return values


class LaunchEnvironment:
    """Keep the original shell and the selected paths stable across worker replacements."""

    def __init__(self, override: Path | None = None):
        cwd = Path.cwd()
        self.inherited = dict(os.environ)
        self.path = cwd / ".env"
        self._values = None
        self.override = override.expanduser().absolute() if override else None

    def resolve(self) -> dict[str, str]:
        if self._values is not None:
            return self._values.copy()
        values = _read(self.path, optional=True)
        values.update(self.inherited)
        if self.override:
            values.update(_read(self.override))
        self._values = values.copy()
        return values

    @contextmanager
    def applied(self):
        """Limit changes to a single in-process CLI invocation."""
        changes = {k: v for k, v in self.resolve().items() if self.inherited.get(k) != v}
        try:
            os.environ.update(changes)
            yield
        finally:
            for name in changes:
                if name in self.inherited:
                    os.environ[name] = self.inherited[name]
                else:
                    os.environ.pop(name, None)
