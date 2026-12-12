"""Configuration for the reme start command."""

from ..schema import ApplicationConfig
from ..utils.logging import get_logger
from .loader import resolve_app_config

_APP_CONFIG_KEYS = set(ApplicationConfig.model_fields)
SERVICE_CONFIG_SECTIONS = frozenset({"service", "plugins"})


def prepare_start_config(kwargs: dict) -> dict:
    """Resolve ``reme start`` kwargs, translating top-level ``job=...`` into internal cli service config."""
    if "job" not in kwargs:
        return resolve_app_config(**kwargs)
    return _prepare_job_start_config(dict(kwargs))


def prepare_start_connection(arguments: dict) -> dict:
    """Resolve the service and its enabled plugins before starting it."""
    if "job" in arguments:
        return {"service": {"backend": "cli"}}
    from ..plugin import resolve_plugin_runtime

    config = resolve_app_config(
        log_config=False,
        _sections=SERVICE_CONFIG_SECTIONS,
        **arguments,
    )
    return {"service": resolve_plugin_runtime(config).config.get("service") or {}, "plugins": config.get("plugins", [])}


def should_precheck_start(config: dict) -> bool:
    """CLI service does not bind a port, so it should skip service port prechecks."""
    service = config.get("service")
    return not (isinstance(service, dict) and service.get("backend") == "cli")


def _prepare_job_start_config(kwargs: dict) -> dict:
    """Translate ``reme start job=...`` args into the internal cli service fields."""
    job = kwargs.pop("job")
    config_kwargs: dict = {}
    job_args: dict = {}

    for key, value in kwargs.items():
        if key == "config" or key in _APP_CONFIG_KEYS:
            config_kwargs[key] = value
        else:
            job_args[key] = value

    # One-shot CLI jobs should print only their answer by default. Reconfigure
    # before resolve_app_config() so even config-loading logs stay off stdout.
    if "log_to_console" not in config_kwargs:
        get_logger(log_to_console=False, log_to_file=False, force_init=True)

    config = resolve_app_config(**config_kwargs)
    if "enable_logo" not in config_kwargs:
        config["enable_logo"] = False
    if "log_to_console" not in config_kwargs:
        config["log_to_console"] = False
    service = dict(config.get("service") or {})
    service.update({"backend": "cli", "job": job, "job_args": job_args})
    config["service"] = service
    return config
