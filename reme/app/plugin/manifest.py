import re
from importlib.util import find_spec
from pathlib import Path

from ..config.loader import read_config


def manifest(entry):
    module = entry.module
    path = Path(entry.dist.locate_file(module.replace(".", "/") + "/plugin.yaml"))
    if not path.is_file():
        # Editable installs often keep only the distribution metadata in site-packages.
        top, *parts = module.split(".")
        spec = find_spec(top)
        roots = spec.submodule_search_locations if spec else None
        if roots:
            path = Path(next(iter(roots))).joinpath(*parts, "plugin.yaml")
    data = read_config(path)
    unknown = set(data) - {"requires", "backends", "defaults"}
    if unknown:
        raise ValueError(f"{path}: unsupported plugin fields {unknown}")
    for key, pattern in (("requires", r"[\w-]+(?:\.[\w-]+)*"), ("backends", r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")):
        values = data.get(key, [])
        if not isinstance(values, list) or not all(isinstance(v, str) and re.fullmatch(pattern, v) for v in values):
            hint = ". Declare package versions in pyproject.toml" if key == "requires" else ""
            raise ValueError(f"{path}: {key} must be a list of names{hint}")
    defaults = data.get("defaults", {})
    if not isinstance(defaults, dict) or set(defaults) - {"components", "jobs", "schedules"}:
        raise ValueError(f"{path}: only components, jobs and schedules are allowed in defaults")
    return data
