from functools import cached_property
from importlib import import_module

from ..schema import FlowError
from .discovery import discover
from .manifest import manifest


class PluginManager:
    def __init__(self, registry, group):
        self.registry = registry
        self.group = group
        self.loaded = {}
        self.bindings = {}
        self._configs = {}

    @cached_property
    def entries(self):
        return discover(self.group)

    def entry(self, name):
        choices = self.entries.get(name, ())
        if not choices or name in {"app", "builtin"}:
            raise ValueError(f"unknown or reserved plugin {name}")
        if len(choices) != 1:
            sources = [f"{e.module} ({e.dist.version})" for e in choices]
            raise ValueError(f"duplicate plugin {name}: {sources}")
        return choices[0]

    def resolve(self, names):
        """Read the complete dependency graph before importing any implementation."""
        result = {}

        def visit(name, chain):
            if name in result:
                return
            route = " -> ".join((*chain, name))
            if name in chain:
                raise ValueError(f"plugin cycle: {route}")
            try:
                cfg = manifest(self.entry(name))
            except (ValueError, OSError, FlowError) as exc:
                raise ValueError(f"{route}: {exc}") from exc
            for dep in cfg.get("requires", []):
                visit(dep, (*chain, name))
            result[name] = cfg

        if not isinstance(names, list) or not all(isinstance(n, str) and n.strip() for n in names):
            raise ValueError("plugins must be a list of entry names")
        for name in names:
            visit(name, ())
        self._configs = result
        return result

    def activate(self, name, *, binding=None):
        if name in self.loaded:
            raise ValueError(f"duplicate plugin {name}")
        entry = self.entry(name)
        if binding is not None:
            if entry.dist.version != binding["version"] or entry.module != binding["module"]:
                raise FlowError("version_unavailable")
            cfg = binding["declarations"]
        else:
            cfg = self._configs[name] if name in self._configs else manifest(entry)
        backends = cfg.get("backends", [])
        for path in backends:
            root = entry.module.split(".")[0]
            module = path if path.startswith(root + ".") or path == root else f"{entry.module}.{path}"
            try:
                implementation = import_module(module)
            except ImportError as exc:
                raise ValueError(f"Plugin {name}: cannot import {module}: {exc}") from exc
            self.registry.collect(implementation, name)
        defaults = cfg.get("defaults", {})
        self.bindings[name] = {
            "module": entry.module,
            "version": entry.dist.version,
            "declarations": {
                "backends": backends,
                "requires": cfg.get("requires", []),
                "defaults": {"jobs": dict.fromkeys(defaults.get("jobs", {}))},
            },
        }
        self.loaded[name] = {
            "name": name,
            "version": entry.dist.version,
            "enabled": True,
            "backends": backends,
            "requires": cfg.get("requires", []),
            "jobs": list(defaults.get("jobs", {})),
        }
        return defaults

    def inspect(self, req):
        if req.action == "list":
            return list(self.loaded.values())
        if req.name not in self.loaded:
            raise FlowError("not_found")
        return self.loaded[req.name]
