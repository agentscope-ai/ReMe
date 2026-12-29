"""Immutable deployment snapshots. Restoring a plan never reads YAML or expands variables."""

import json
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

from pydantic_core import to_jsonable_python

from .._version import __version__
from ..core.dependencies import refs
from ..core.paths import Paths
from ..core.registry import Registry
from ..plugin import PluginManager
from ..plugin.discovery import plugin_source
from ..schema import FlowError
from .assembly import register_modules


def versions(cls, plugins, names):
    return {
        "framework": __version__,
        "application": cls.app_name,
        "entry": f"{cls.__module__}:{cls.__qualname__}",
        "version": cls.version,
        "modules": [module.__name__ for module in cls.backends],
        "plugins": {name: plugin_source(plugins.entry(name)) for name in names},
    }


def _case_keys(steps, *, encode):
    # JSON object keys lose scalar types. Keep typed switch keys as ordered pairs on the wire.
    for entry in steps:
        if "switch" in entry:
            cases = entry["cases"]
            if encode:
                entry["cases"] = list(cases.items())
            else:
                entry["cases"] = dict(cases)
            for branch in (cases if encode else entry["cases"]).values():
                _case_keys(branch, encode=encode)
            _case_keys(entry.get("default", []), encode=encode)
    return steps


def _decode_config(application, raw):
    for job in raw["jobs"].values():
        _case_keys(job["steps"], encode=False)
    return application.config_model.model_validate(raw)


@dataclass(frozen=True)
class RuntimePlan:
    application: type
    payload: str
    registry: Registry
    plugins: PluginManager
    paths: Paths
    mode: str

    def for_application(self, application):
        # An in-process plan already holds a registry bound to its application class.
        if self.application is not application:
            raise FlowError("version_unavailable")
        return self

    @property
    def config(self):
        return _decode_config(self.application, json.loads(self.payload)["config"])

    @cached_property
    def mcp_tools(self):
        return MappingProxyType(json.loads(self.payload)["mcp_tools"])

    @cached_property
    def routes(self):
        return tuple(tuple(entry) for entry in json.loads(self.payload)["routes"])

    @classmethod
    def build(cls, application, cfg, paths, registry, plugins, mode, sources, routes, tools):
        normalized = cfg.model_dump(mode="json", exclude={"jobs": {"__all__": {"steps"}}})
        for name, job in cfg.jobs.items():
            # Encode typed switch keys before converting dates and other YAML scalars to JSON.
            steps = _case_keys(job.model_dump(include={"steps"})["steps"], encode=True)
            normalized["jobs"][name]["steps"] = to_jsonable_python(steps)
        normalized["workspace"].update(
            root=str(paths.workspace), instance=paths.instance, state_root=str(paths.state_root)
        )
        payload = json.dumps(
            dict(
                config=normalized,
                mode=mode,
                routes=routes,
                mcp_tools=tools,
                bindings=plugins.bindings,
                owners={section: dict(group) for section, group in registry.owners.items()},
                launch=str(paths.launch),
                sources=sources,
                versions=versions(application, plugins, plugins.bindings),
            ),
            allow_nan=False,
        )
        return cls(application, payload, registry, plugins, paths, mode)

    @classmethod
    def restore(cls, application, payload):
        from .compiler import validate_plan

        data = json.loads(payload)
        registry, plugins = register_modules(application)
        # Verify every installed entry before importing any plugin implementation.
        try:
            current = versions(application, plugins, data["bindings"])
        except ValueError as exc:
            raise FlowError("version_unavailable", str(exc)) from exc
        if current != data["versions"]:
            raise FlowError("version_unavailable")
        cfg = _decode_config(application, data["config"])
        for name, binding in data["bindings"].items():
            plugins.activate(name, binding=binding)
        registry.owners = data["owners"]
        paths = Paths.resolve(application.app_name, cfg.workspace, data["launch"])
        routes, tools = validate_plan(application, cfg, paths, registry, data["mode"])
        if routes != data["routes"]:
            raise FlowError("version_unavailable", "Application routes changed")
        if tools != data["mcp_tools"]:
            raise FlowError("version_unavailable", "Application MCP tools changed")
        return cls(application, payload, registry, plugins, paths, data["mode"])

    def snapshot(self, task):
        from ..task.catalog import TaskCatalog

        return TaskCatalog(self.registry).snapshot(self, task)

    def explain(self, path=None):
        data = json.loads(self.payload)
        cfg = self.config
        names = [n for n, j in cfg.jobs.items() if j.enabled and j.expose]
        result = {
            "instance": self.paths.instance,
            "versions": data["versions"],
            "schedules": list(cfg.schedules),
            "http": names,
            "mcp": list(data["mcp_tools"].values()),
        }
        if cfg.service.web.enabled:
            result["web"] = names
        if data["routes"]:
            result["routes"] = data["routes"]
        if path is not None:
            result["source"] = self._source(data, path)
        return result

    def _source(self, data, path):
        parts = path.split(".")
        if not all(parts):
            raise ValueError(f"Unknown configuration path: {path}")
        sources = data["sources"]
        labels = sorted({v for k, v in sources.items() if k == path or k.startswith(path + ".")})
        if labels:
            return labels[0] if len(labels) == 1 else labels

        # Only report a default for an actual field. Removed backends and misspelled
        # settings must not inherit a source from an earlier layer.
        node = data["config"]
        source = "schema default"
        for i, part in enumerate(parts):
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdecimal() and int(part) < len(node):
                node = node[int(part)]
                # Lists come from a single layer. Validate the rest of the path before reporting it.
                source = sources.get(".".join(parts[:i]), source)
            elif parts[0] == "components" and i == 4 and i == len(parts) - 1:
                binding = data["config"]["components"][parts[1]][parts[2]]
                backend = self.registry.get(parts[1], binding["backend"])
                if parts[3] == "refs" and part in refs(backend):
                    return "schema default"
                if parts[3] == "settings" and any(
                    (field.alias or name) == part for name, field in backend.settings_model.model_fields.items()
                ):
                    return "schema default"
                raise ValueError(f"Unknown configuration path: {path}")
            else:
                raise ValueError(f"Unknown configuration path: {path}")
        return source
