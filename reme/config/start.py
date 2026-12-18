"""Select configuration for connection discovery or a single local Job."""

from collections.abc import Callable

SERVICE_CONFIG_SECTIONS = frozenset({"service", "plugins"})


def connection_config(arguments: dict, *, get_config_dir: Callable[[], str] | None = None) -> dict:
    """Read only the sections needed to select a listener or a client."""
    from .loader import resolve_app_config

    keys = {"config", *SERVICE_CONFIG_SECTIONS}
    overrides = {key: arguments[key] for key in keys.intersection(arguments)}
    return resolve_app_config(
        log_config=False, _sections=SERVICE_CONFIG_SECTIONS, _get_config_dir=get_config_dir, **overrides
    )


def local_job_config(arguments: dict) -> tuple[str, dict, dict]:
    """Split startup overrides from the original, unaliased Job arguments."""
    from ..schema import ApplicationConfig
    from .loader import resolve_app_config

    options = dict(arguments)
    name = options.pop("job")
    if not isinstance(name, str) or not name:
        raise ValueError("job must be a non-empty Job name")
    keys = {"config", *ApplicationConfig.model_fields}
    overrides = {key: options.pop(key) for key in keys.intersection(options)}
    overrides.setdefault("enable_logo", False)
    overrides.setdefault("log_to_console", False)
    return name, options, resolve_app_config(log_config=False, **overrides)
