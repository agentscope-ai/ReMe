"""Parser for YAML config with CLI argument overrides."""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

from .environment import expand_env_vars

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "builtin" / "config"
_MANAGED_CONFIG = _CONFIG_DIR / "_managed.yaml"
_PRESETS = {p.stem: p for p in _CONFIG_DIR.rglob("*.yaml") if not p.name.startswith("_") and p.is_file()}


def _config_path(name: str, directory: Callable[[], str | Path] | None = None) -> Path:
    """Presets use a name. File paths are relative to the caller or the declaring file."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a config name or file path")
    if name in _PRESETS:
        return _PRESETS[name]
    path = Path(name)
    if path.suffix not in {".yaml", ".yml", ".json"}:
        raise FileNotFoundError(f"Unknown config {name!r}. Available presets: {', '.join(sorted(_PRESETS))}")
    if directory is not None and not path.is_absolute():
        path = Path(directory()) / path
    path = path.resolve()
    if path == _MANAGED_CONFIG:
        raise ValueError("Managed jobs are reserved for supervised workers")
    return path


def _load_config(path: Path, *, sections, environment, stack: tuple[Path, ...] = ()) -> dict:
    """Merge parent configurations in declaration order, then apply local values."""
    if path in stack:
        chain = " -> ".join(map(str, (*stack, path)))
        raise ValueError(f"Circular config inheritance: {chain}")
    config = _read_config_file(path, sections=sections, environment=environment)
    parents = config.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list):
        raise ValueError(f"Expected a config name or list in 'extends': {path}")
    merged = {}
    for parent in parents:
        source = _config_path(parent, lambda: path.parent)
        base = _load_config(source, sections=sections, environment=environment, stack=(*stack, path))
        merged = deep_merge_config(merged, base)
    return deep_merge_config(merged, config)


def _read_config_file(
    path: Path,
    *,
    sections: frozenset[str] | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict:
    """Read YAML or JSON file based on extension. Expands ${ENV_VAR}."""
    with path.open(encoding="utf-8") as f:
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
    config: str = "default",
    log_config: bool = True,
    _get_config_dir: Callable[[], str] | None = None,
    _sections: frozenset[str] | None = None,
    _environment: Mapping[str, str] | None = None,
    **kwargs,
) -> dict:
    """Load one preset or file, then apply explicitly supplied overrides."""
    path = _config_path(config, _get_config_dir)
    if log_config:
        from ..utils.logging import get_logger

        get_logger(log_to_file=False).info(f"Loading config: {config}")
    base = _load_config(path, sections=_sections, environment=_environment)
    if _sections is not None:
        kwargs = {key: value for key, value in kwargs.items() if key in _sections}
    return deep_merge_config(base, kwargs)
