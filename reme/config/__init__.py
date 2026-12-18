"""Configuration loading and CLI argument parsing."""

from typing import TYPE_CHECKING

from .arguments import parse_action, parse_args, parse_dot_notation, parse_kwargs
from .environment import UndefinedEnvironmentVariableError, expand_env_vars, load_env, parse_env_file

if TYPE_CHECKING:
    from .loader import deep_merge_config, resolve_app_config


def __getattr__(name):
    # An already running worker advertises its connection settings without YAML.
    if name not in ("deep_merge_config", "resolve_app_config"):
        raise AttributeError(name)
    from . import loader

    value = getattr(loader, name)
    globals()[name] = value
    return value


__all__ = [
    "UndefinedEnvironmentVariableError",
    "deep_merge_config",
    "expand_env_vars",
    "load_env",
    "parse_action",
    "parse_args",
    "parse_dot_notation",
    "parse_env_file",
    "parse_kwargs",
    "resolve_app_config",
]
