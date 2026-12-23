"""Parser for YAML config with CLI argument overrides."""

import json
from collections.abc import Callable, Mapping
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import Any

import yaml

from ..core.entry_point import (
    CONFIG_ENTRY_POINT_GROUP,
    find_entry_points,
    load_entry_point,
    unique_entry_point,
)
from .environment import expand_env_vars

_CONFIG_DIR = Path(__file__).parent.parent / "builtin" / "config"
# Extensions in priority order: yaml > yml > json when stems collide
_SUPPORTED_EXTS = (".yaml", ".yml", ".json")


def _is_public_config(path: Path) -> bool:
    return not path.name.startswith("_") and path.suffix in _SUPPORTED_EXTS and path.is_file()


def _discover_configs() -> dict[str, Path]:
    """Register built-in presets by file stem, including backend presets."""
    discovered: dict[str, Path] = {}
    if _CONFIG_DIR.is_dir():
        # Sort by ext priority so registration order is deterministic across filesystems
        files = sorted(
            (p for p in _CONFIG_DIR.rglob("*") if _is_public_config(p)),
            key=lambda p: (_SUPPORTED_EXTS.index(p.suffix), p),
        )
        for p in files:
            discovered.setdefault(p.stem, p)
    return discovered


_CONFIG_REGISTRY = _discover_configs()


def _external_config_path(name: str, entry: EntryPoint | None) -> Path | None:
    """Resolve an installed plugin config exposed through ``reme.configs``."""
    if entry is None:
        return None
    value = load_entry_point(entry, invoke=True)
    path = Path(value)
    if path.suffix not in _SUPPORTED_EXTS or not path.is_file():
        raise ValueError(f"Config entry point '{name}' did not resolve to a YAML or JSON file")
    return path


def _load_config(
    name_or_path: str,
    encoding: str = "utf-8",
    _stack: tuple[str, ...] = (),
    *,
    get_config_dir: Callable[[], str] | None = None,
    sections: frozenset[str] | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict:
    """Load a built-in, installed-plugin, or direct YAML/JSON config."""
    if name_or_path in _stack:
        chain = " -> ".join((*_stack, name_or_path))
        raise ValueError(f"Circular config inheritance: {chain}")

    built_in = _CONFIG_REGISTRY.get(name_or_path)
    external_entries = find_entry_points(CONFIG_ENTRY_POINT_GROUP, name_or_path)
    if built_in is not None and external_entries:
        raise ValueError(f"Config '{name_or_path}' is provided by both ReMe and an installed distribution")
    if built_in is not None:
        return _load_config_path(built_in, name_or_path, encoding, _stack, get_config_dir, sections, environment)

    external_entry = unique_entry_point(external_entries, name_or_path, provider="Config")
    external = _external_config_path(name_or_path, external_entry)
    if external is not None:
        return _load_config_path(external, name_or_path, encoding, _stack, get_config_dir, sections, environment)

    p = Path(name_or_path)
    if p.suffix in _SUPPORTED_EXTS:
        candidates = [p]
        if not p.is_absolute():
            config_dir = Path(get_config_dir()) if get_config_dir is not None else Path()
            candidates = [config_dir / p]
            if _is_public_config(_CONFIG_DIR / p):
                candidates.append(_CONFIG_DIR / p)
        for candidate in candidates:
            if candidate.exists():
                identity = str(candidate.resolve())
                return _load_config_path(candidate, identity, encoding, _stack, get_config_dir, sections, environment)
        raise FileNotFoundError(f"Config file not found: {p}")

    known = ", ".join(sorted(_CONFIG_REGISTRY)) if _CONFIG_REGISTRY else "none"
    raise FileNotFoundError(f"Config file not found: {name_or_path}. Available: {known}")


def _load_config_path(
    path: Path,
    identity: str,
    encoding: str,
    stack: tuple[str, ...],
    get_config_dir: Callable[[], str] | None,
    sections: frozenset[str] | None,
    environment: Mapping[str, str] | None,
) -> dict:
    """Load one config and merge its optional parents before its own values."""
    config = _read_config_file(path, encoding, sections=sections, environment=environment)
    raw_parents = config.pop("extends", ())
    parents = [raw_parents] if isinstance(raw_parents, str) else list(raw_parents or ())
    merged: dict = {}
    for parent in parents:
        if not isinstance(parent, str) or not parent:
            raise ValueError(f"Config 'extends' entries must be non-empty strings: {path}")
        parent_name = parent
        relative = path.parent / parent
        if Path(parent).suffix in _SUPPORTED_EXTS and relative.is_file():
            parent_name = str(relative.resolve())
        parent_config = _load_config(
            parent_name,
            encoding,
            (*stack, identity),
            get_config_dir=get_config_dir,
            sections=sections,
            environment=environment,
        )
        merged = deep_merge_config(merged, parent_config)
    return deep_merge_config(merged, config)


def _read_config_file(
    path: Path,
    encoding: str = "utf-8",
    *,
    sections: frozenset[str] | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict:
    """Read YAML or JSON file based on extension. Expands ${ENV_VAR}."""
    with path.open(encoding=encoding) as f:
        if path.suffix == ".json":
            result = json.load(f)
        else:
            result = yaml.safe_load(f)
    if result is None:
        return {}
    if not isinstance(result, dict):
        raise ValueError(f"Config root must be a mapping/object: {path}")
    if sections is not None:
        result = {key: value for key, value in result.items() if key in sections or key == "extends"}
    return expand_env_vars(result, environment=environment)


def deep_merge_config(base: Mapping[str, Any], update: Mapping[str, Any], _path=()) -> dict[str, Any]:
    """Recursively merge configuration mappings without mutating either input."""
    result = dict(base)
    for k, v in update.items():
        if _path == ("components",) and v is None:
            # A preset can drop a component group inherited from its parent.
            result.pop(k, None)
            continue
        if k in result and isinstance(result[k], Mapping) and isinstance(v, Mapping):
            path = (*_path, k)
            previous = result[k]
            if "backend" in v and previous.get("backend") not in (None, v["backend"]):
                if len(path) == 3 and path[0] == "components":
                    previous = {}
                elif path == ("service",):
                    shared = {
                        "jobs",
                        "cli_aliases",
                        "show_metadata",
                        "host",
                        "port",
                        "mcp_path",
                        "injected_job_kwargs",
                        "tool_error_on_failure",
                    }
                    previous = {key: previous[key] for key in shared & previous.keys()}
            result[k] = deep_merge_config(previous, v, path)
        else:
            result[k] = v
    return result


def resolve_app_config(
    *,
    log_config: bool = True,
    _get_config_dir: Callable[[], str] | None = None,
    _sections: frozenset[str] | None = None,
    _environment: Mapping[str, str] | None = None,
    **kwargs,
) -> dict:
    """Resolve full app-start config: load `config=path` file, fall back to
    `default`, then deep-merge with the remaining kwargs as overrides.

    Service discovery supplies ``_get_config_dir`` to obtain the running
    process's working directory only when resolving relative file paths.

    Therefore ``reme start plugins=[...]`` layers that plugin selection over
    ``default.yaml`` without requiring an explicit ``config=default``.

    Set ``log_config=False`` for user-facing client calls that should print only
    the requested job's output.
    """
    from ..utils.logging import get_logger

    logger = get_logger(log_to_file=False)
    configs: list[dict] = []

    config_value = kwargs.get("config")
    if isinstance(config_value, str):
        kwargs.pop("config")
        if log_config:
            logger.info(f"Loading config: {config_value}")
        configs.append(
            _load_config(config_value, get_config_dir=_get_config_dir, sections=_sections, environment=_environment),
        )
    elif "default" in _CONFIG_REGISTRY:
        if log_config:
            logger.info("No config specified, loading 'default'")
        configs.append(_load_config("default", sections=_sections, environment=_environment))

    configs.append(kwargs if _sections is None else {key: value for key, value in kwargs.items() if key in _sections})

    merged: dict = {}
    for cfg in configs:
        merged = deep_merge_config(merged, cfg)

    return merged
