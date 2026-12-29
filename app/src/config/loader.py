from copy import deepcopy
from importlib.resources import files
from pathlib import Path

from ..schema import FlowError


def merge(base, override):
    result = deepcopy(base)
    for k, v in override.items():
        result[k] = merge(result[k], v) if isinstance(v, dict) and isinstance(result.get(k), dict) else deepcopy(v)
    return result


def read_config(filename):
    from .yaml_loader import load_mapping

    path = filename if hasattr(filename, "read_text") else Path(filename)
    try:
        return load_mapping(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise FlowError("invalid_config", f"{path}: {error.strerror}") from None
    except FlowError as error:
        raise FlowError(error.code, f"{path}: {error}") from None


def resource(ref):
    module, name = ref.split(":", 1)
    return read_config(files(module).joinpath(name))


def layers(cls, options, launch=None):
    """Resolve config files in order, relative to the file that extends them."""
    root = Path(launch or Path.cwd())
    default = cls.defaults
    selection = options.get("config")
    if selection is None:
        selection = cls.select_preset(options)
    if selection is None:
        return []
    parts = []

    def expand(ref, parent, chain):
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError("empty config name")
        ref = ref.strip()
        if ref == "default" and default:
            package, filename = default.split(":", 1)
            path = files(package).joinpath(filename)
        elif "/" not in ref and not ref.endswith((".yaml", ".yml")) and default:
            package, filename = default.split(":", 1)
            path = Path(str(files(package).joinpath(filename))).parent.joinpath(ref + ".yaml")
        else:
            path = parent / Path(ref).expanduser()
        path = Path(str(path)).resolve()
        if path in chain:
            raise ValueError("extends cycle: " + " -> ".join(map(str, (*chain, path))))
        data = read_config(path)
        parents = data.pop("extends", [])
        if not isinstance(parents, list):
            parents = [parents]
        for item in parents:
            expand(item, path.parent, (*chain, path))
        parts.append((str(path), data))

    if not isinstance(selection, str):
        raise ValueError("config must be a comma-separated list of names")
    for ref in selection.split(","):
        expand(ref, root, ())
    return parts


def plugin_names(value):
    if not isinstance(value, list) or not all(isinstance(name, str) and name.strip() for name in value):
        raise ValueError("plugins must be a list of entry names")
    return value


def selection(cls, parts, overrides):
    """An explicit list replaces the YAML selection, including an empty list."""
    if "plugins" in overrides:
        names = plugin_names(overrides["plugins"])
    else:
        names = [name for _, data in parts for name in plugin_names(data.get("plugins", []))]
    selected = cls.select_plugins(list(dict.fromkeys(expand_environment(names, "plugins"))))
    return list(dict.fromkeys(plugin_names(selected)))


def service_settings(cls, config):
    """Use the same service defaults for the server and remote CLI."""
    service = config.get("service", {})
    if not isinstance(service, dict):
        raise FlowError("invalid_config", "service must be a mapping")
    prefix = cls.env_prefix()
    return {"port": cls.default_port, "token_env": prefix + "_TOKEN", **service}


def locate(cls, config):
    extra = dict(config)
    parts = layers(cls, extra)
    extra.pop("config", None)
    result = {}
    for _, data in parts:
        result = merge(result, data)
    result = merge(result, extra)
    result["plugins"] = selection(cls, parts, extra)
    return result


def expand_mapping(values: dict, path: str = "") -> dict:
    return {k: expand_environment(v, f"{path}.{k}" if path else str(k)) for k, v in values.items()}


def expand_environment(value, path=""):
    """Only evaluate placeholders in effective configuration values."""
    import os
    import re

    if isinstance(value, dict):
        return expand_mapping(value, path)
    if isinstance(value, list):
        return [expand_environment(v, f"{path}[{i}]") for i, v in enumerate(value)]
    if not isinstance(value, str):
        return value

    def replace(match):
        name, default = match.groups()
        if name in os.environ and (os.environ[name] or default is None):
            return os.environ[name]
        if default is not None:
            return default
        raise ValueError(f"{path}: missing environment variable {name}")

    return re.sub(r"\${([a-zA-Z_]\w*)(?::-([^}]*))?}", replace, value)
