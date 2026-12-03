"""Profile-local configuration for the Hermes ReMe memory provider."""

from __future__ import annotations

import json
import math
import os
import tempfile

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .client import ReMeHttpClient, normalize_http_endpoint

CONFIG_DIRECTORY = "reme"
CONFIG_FILENAME = "config.json"


class ReMeConfigError(ValueError):
    """Raised when provider configuration is invalid."""


@dataclass(frozen=True)
class ReMeConfig:
    """Connection and recall settings for one Hermes profile."""

    endpoint: str = "http://127.0.0.1:2333"
    request_timeout: float = 600.0
    recall_timeout: float = 5.0
    health_timeout: float = 2.0
    health_retry_seconds: float = 30.0
    shutdown_timeout: float = 30.0
    recall_limit: int = 5


def config_path(hermes_home: str | Path) -> Path:
    """Return the path used by Hermes' generic provider configuration UI."""
    return Path(hermes_home).expanduser() / CONFIG_DIRECTORY / CONFIG_FILENAME


def _default_hermes_home() -> Path:
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home())


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReMeConfigError(
            f"Unable to read ReMe provider config {path}: {exc}",
        ) from exc
    if not isinstance(loaded, dict):
        raise ReMeConfigError(
            f"ReMe provider config must contain a JSON object: {path}",
        )
    return loaded


def _config_values(home: Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    values = _read_json_object(config_path(home))
    if overrides:
        values.update({key: value for key, value in overrides.items() if value is not None})
        if overrides.get("endpoint"):
            # Setup explicitly selects an HTTP service, including when replacing an old profile.
            values.pop("mode", None)
    legacy = home / "reme.json"
    # Older releases merged these files. A partial profile could still select an in-process workspace.
    if legacy.is_file() and (
        "endpoint" not in values
        or ("mode" not in values and str(_read_json_object(legacy).get("mode") or "http").strip().lower() != "http")
    ):
        raise ReMeConfigError(
            f"Move settings from {legacy} to {config_path(home)}, set 'endpoint', and retire {legacy}.",
        )
    return values


def _positive_float(value: Any, key: str, default: float) -> float:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        raise ReMeConfigError(f"'{key}' must be a positive number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ReMeConfigError(f"'{key}' must be a positive number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ReMeConfigError(f"'{key}' must be a positive number")
    return number


def _positive_int(value: Any, key: str, default: int) -> int:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        raise ReMeConfigError(f"'{key}' must be a positive integer")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ReMeConfigError(f"'{key}' must be a positive integer") from exc
    if number <= 0 or (isinstance(value, float) and not value.is_integer()):
        raise ReMeConfigError(f"'{key}' must be a positive integer")
    return number


def parse_config(values: dict[str, Any]) -> ReMeConfig:
    """Validate and normalize an already loaded configuration mapping."""
    defaults = ReMeConfig()
    if str(values.get("mode") or "http").strip().lower() != "http":
        raise ReMeConfigError(
            "Hermes requires a ReMe HTTP service. Start it with your existing workspace, "
            "remove 'mode' from the profile configuration, and set 'endpoint' to its URL.",
        )
    try:
        endpoint = normalize_http_endpoint(values.get("endpoint", defaults.endpoint))
    except ValueError as exc:
        raise ReMeConfigError(str(exc)) from exc

    return ReMeConfig(
        endpoint=endpoint,
        request_timeout=_positive_float(
            values.get("request_timeout"),
            "request_timeout",
            defaults.request_timeout,
        ),
        recall_timeout=_positive_float(
            values.get("recall_timeout"),
            "recall_timeout",
            defaults.recall_timeout,
        ),
        health_timeout=_positive_float(
            values.get("health_timeout"),
            "health_timeout",
            defaults.health_timeout,
        ),
        health_retry_seconds=_positive_float(
            values.get("health_retry_seconds"),
            "health_retry_seconds",
            defaults.health_retry_seconds,
        ),
        shutdown_timeout=_positive_float(
            values.get("shutdown_timeout"),
            "shutdown_timeout",
            defaults.shutdown_timeout,
        ),
        recall_limit=_positive_int(
            values.get("recall_limit"),
            "recall_limit",
            defaults.recall_limit,
        ),
    )


def load_config(hermes_home: str | Path | None = None) -> ReMeConfig:
    """Load the active Hermes profile configuration."""
    home = Path(hermes_home).expanduser() if hermes_home is not None else _default_hermes_home()
    return parse_config(_config_values(home))


def save_config(values: dict[str, Any], hermes_home: str | Path) -> ReMeConfig:
    """Validate and atomically write config in the current Hermes layout."""
    home = Path(hermes_home).expanduser()
    current = config_path(home)
    validated = parse_config(_config_values(home, values))
    ReMeHttpClient(validated.endpoint, timeout=validated.request_timeout).health(timeout=validated.health_timeout)

    current.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{current.name}.", dir=current.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                asdict(validated),
                handle,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, current)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return validated
