from copy import deepcopy
from importlib.resources import files
from pathlib import Path

import yaml

from ..schema import FlowError


def merge(base, override, path=()):
    result = deepcopy(base)
    for k, v in override.items():
        result[k] = (
            merge(result[k], v, (*path, k)) if isinstance(v, dict) and isinstance(result.get(k), dict) else deepcopy(v)
        )
    return result


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key, _ in node.value:
            if key.tag == "tag:yaml.org,2002:merge":
                continue
            if not isinstance(key, yaml.ScalarNode):
                raise FlowError("invalid_config", f"expected a scalar key at line {key.start_mark.line + 1}")
            value = self.construct_object(key)
            if value in keys:
                raise FlowError("invalid_config", f"duplicate YAML key at line {key.start_mark.line + 1}")
            keys.add(value)
        return super().construct_mapping(node, deep=deep)


def read_config(filename):
    path = filename if hasattr(filename, "read_text") else Path(filename)
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    except OSError as error:
        raise FlowError("invalid_config", f"{path}: {error.strerror}") from None
    except FlowError as error:
        raise FlowError(error.code, f"{path}: {error}") from None
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        where = f" at line {mark.line + 1}" if mark else ""
        raise FlowError("invalid_config", f"{path}: invalid YAML{where}") from None
    if data is not None and not isinstance(data, dict):
        raise FlowError("invalid_config", f"{path}: expected a YAML mapping")
    return data or {}


def resource(ref):
    module, name = ref.split(":", 1)
    return read_config(files(module).joinpath(name))


def layers(cls, selection=None, launch=None):
    """Resolve config files in order, relative to the file that extends them."""
    root = Path(launch or Path.cwd())
    default = cls.defaults
    if selection is None and not default:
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

    if selection is not None and not isinstance(selection, str):
        raise ValueError("config must be a comma-separated list of names")
    for ref in ("default" if selection is None else selection).split(","):
        expand(ref, root, ())
    return parts


def plugin_names(value):
    if not isinstance(value, list) or not all(isinstance(name, str) and name.strip() for name in value):
        raise ValueError("plugins must be a list of entry names")
    return value


def selection(parts, overrides):
    names = []
    for _, data in parts:
        names.extend(plugin_names(data.get("plugins", [])))
    # YAML layers add plugins in order. An explicit list replaces the selection, even when empty.
    return overrides.get("plugins", list(dict.fromkeys(names)))


def service_settings(cls, config):
    """Use the same service defaults for the server and remote CLI."""
    service = config.get("service", {})
    if not isinstance(service, dict):
        raise FlowError("invalid_config", "service must be a mapping")
    prefix = cls.env_prefix()
    return {"port": cls.default_port, "token_env": prefix + "_TOKEN", **service}


def locate(cls, config):
    extra = dict(config)
    parts = layers(cls, extra.pop("config", None))
    result = {}
    for _, data in parts:
        result = merge(result, data)
    result = merge(result, extra)
    result["plugins"] = selection(parts, extra)
    return result


def expand_environment(value, path=""):
    """Only evaluate placeholders in effective configuration values."""
    import os
    import re

    if isinstance(value, dict):
        return {k: expand_environment(v, f"{path}.{k}" if path else str(k)) for k, v in value.items()}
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
