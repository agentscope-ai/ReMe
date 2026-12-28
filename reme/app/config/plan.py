"""Compile a deployment once. Children bind the serialized plan without reading YAML."""

import copy
import json
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from importlib import import_module
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

from .. import builtin
from ..._version import __version__
from ..builtin.config import DEFAULT, MANAGED
from ..core.access.policy import MANAGEMENT
from ..core.dependencies import refs, validate_graph
from ..core.paths import Paths
from ..core.registry import Registry, public_names, resolve_name
from ..jobs.base import BaseJob
from ..plugin import PluginManager
from ..plugin.discovery import plugin_source
from ..schema import FlowError
from .loader import expand_environment, layers, merge, resource, service_settings


def web_root(spec, cfg, launch):
    web = cfg.service.web
    if not web.enabled:
        return None
    if web.static_dir:
        root = launch / Path(web.static_dir).expanduser()
    elif spec.web_assets:
        package, name = spec.web_assets.split(":", 1)
        root = Path(str(files(package).joinpath(name)))
    else:
        raise ValueError("service.web requires web_assets or static_dir")
    root = root.resolve()
    index = (root / "index.html").resolve()
    if not index.is_relative_to(root) or not index.is_file():
        raise ValueError("service.web: build the frontend first (missing index.html)")
    return root


def versions(cls, modules, plugins, names):
    return {
        "framework": __version__,
        "application": cls.app_name,
        "entry": f"{cls.__module__}:{cls.__qualname__}",
        "version": cls.version,
        "modules": modules,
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

    @classmethod
    def restore(cls, application, payload):
        data = json.loads(payload)
        registry, plugins, modules = register_modules(application)
        # Verify every installed entry before importing any plugin implementation.
        try:
            current = versions(application, modules, plugins, data["bindings"])
        except ValueError as exc:
            raise FlowError("version_unavailable", str(exc)) from exc
        if current != data["versions"]:
            raise FlowError("version_unavailable")
        cfg = _decode_config(application, data["config"])
        for name, binding in data["bindings"].items():
            plugins.activate(name, binding=binding)
        registry.aliases = data["aliases"]
        validate_graph(cfg, registry, {})
        registry.freeze()
        paths = Paths.resolve(application.app_name, cfg.workspace, data["launch"])
        application.validate_config(cfg, paths)
        return cls(application, payload, registry, plugins, paths)

    def snapshot(self, task):
        data = json.loads(self.payload)
        cfg = data["config"]
        computation = self.application.task_inputs(cfg)
        content = json.dumps([task, data["versions"], computation], sort_keys=True)
        return sha256(content.encode()).hexdigest()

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
        if path is not None:
            result["source"] = self._source(data, path)
        return result

    def _source(self, data, path):
        """Resolve a qualified name against the same instance used by the running application."""
        parts = path.split(".")
        if not all(parts):
            raise ValueError(f"Unknown configuration path: {path}")
        offset = 2 if parts[0] == "components" else 1
        section = ".".join(parts[:offset])
        aliases = data["aliases"].get(section, {})
        full = ".".join(parts[offset : offset + 2])
        if full in aliases:
            parts[offset : offset + 2] = [aliases[full]]

        key = ".".join(parts)
        sources = data["sources"]
        labels = sorted({v for k, v in sources.items() if k == key or k.startswith(key + ".")})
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


def register_modules(cls):
    registry = Registry()
    for path in builtin.backends:
        module = import_module(f"..{path}", builtin.__name__)
        registry.collect(module, "builtin")
    for module in cls.backends:
        registry.collect(module, "app")
    return registry, PluginManager(registry, cls.plugin_group()), [m.__name__ for m in cls.backends]


def _entries(data):
    for key in ("jobs", "schedules"):
        if key in data:
            yield key, data[key]
    components = data.get("components", {})
    if not isinstance(components, dict):
        raise ValueError("components must be a mapping")
    for kind, group in components.items():
        if not isinstance(kind, str):
            raise ValueError("expected a component type")
        yield "components." + kind, group


def _bindings(steps):
    if not isinstance(steps, list):
        raise ValueError("expected a list of steps")
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("expected a step mapping")
        if "parallel" in step:
            yield from step["parallel"]
        elif "switch" in step:
            for branch in step.get("cases", {}).values():
                yield from _bindings(branch)
            yield from _bindings(step.get("default", []))
        else:
            yield step


def assemble(registry, parts):
    """Resolve each reference in its declaring namespace before applying overrides."""
    from collections import defaultdict

    parts = copy.deepcopy(parts)
    names = defaultdict(dict)
    for owner, label, data in parts:
        for section, group in _entries(data):
            if not isinstance(group, dict):
                raise ValueError(f"{label}: {section} must be a mapping")
            for key in group:
                if not isinstance(key, str):
                    raise ValueError(f"{label}: expected a name in {section}")
                if "." not in key:
                    names[section][f"{owner}.{key}"] = None
                elif owner != "app":
                    raise ValueError(f"{label}: define {section} using short names only")
    aliases = {k: public_names(v) for k, v in names.items()}
    registry.aliases = aliases
    sources = {}

    def forget(prefix):
        for key in list(sources):
            if key == prefix or key.startswith(prefix + "."):
                del sources[key]

    def mark(tree, prefix, label):
        if not isinstance(tree, dict):
            sources[prefix] = label
        else:
            sources.pop(prefix, None)
            for k, v in tree.items():
                mark(v, f"{prefix}.{k}" if prefix else str(k), label)

    def same_backend(kind, previous, current, old_owner, owner):
        try:
            return registry.resolve(kind, expand_environment(previous), old_owner) == registry.resolve(
                kind, expand_environment(current), owner
            )
        except ValueError:
            # A replaced backend may refer to a plugin or environment variable no longer present.
            return False

    merged = {}
    owners = {}
    for owner, label, data in parts:
        for section, group in _entries(data):
            entries = list(group.items())
            group.clear()
            for key, value in entries:
                full = key if "." in key else f"{owner}.{key}"
                target = aliases.get(section, {}).get(full)
                if not target:
                    raise ValueError(f"{label}: unknown override {section}.{key}")
                if target in group:
                    raise ValueError(f"{label}: duplicate definition of {section}.{full}")
                if value is not None and not isinstance(value, dict):
                    raise ValueError(f"{label}: {section}.{key} must be a mapping")
                group[target] = value
                if value is None:
                    forget(f"{section}.{target}")
                    continue
                try:
                    if section == "schedules":
                        for field in ("job", "on_start"):
                            job = value.get(field)
                            if isinstance(job, str):
                                ref = resolve_name(names["jobs"], job, owner)
                                if owner != "app" and ref.rpartition(".")[0] != owner:
                                    raise ValueError(f"{field} must reference a job declared by {owner}")
                                value[field] = aliases["jobs"][ref]
                    elif section == "jobs" and "steps" in value:
                        owners[section, target] = owner
                    elif section.startswith("components.") and "backend" in value:
                        kind = section.partition(".")[2]
                        old = merged.get("components", {}).get(kind, {}).get(target)
                        if (
                            old
                            and "backend" in old
                            and not same_backend(kind, old["backend"], value["backend"], owners[section, target], owner)
                        ):
                            old.clear()
                            forget(f"{section}.{target}")
                        owners[section, target] = owner
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{label}: {section}.{key}: {exc}") from exc
        mark(data, "", label)
        merged = merge(merged, data)

    for section, group in _entries(merged):
        for key in list(group):
            if group[key] is None:
                forget(f"{section}.{key}")
                del group[key]
                continue
            owner = owners.get((section, key), "app")
            value = group[key]
            kind = "step" if section == "jobs" else section.partition(".")[2]
            if not kind:
                continue
            path = f"{section}.{key}"
            try:
                for entry in (_bindings(value.get("steps", [])) if kind == "step" else [value]):
                    backend = expand_environment(entry["backend"], path + ".backend")
                    entry["backend"] = registry.resolve(kind, backend, owner)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path}.backend: {exc}") from exc
    return merged, sources


def preflight(cls, cfg, registry, borrowed):
    validate_graph(cfg, registry, borrowed)
    app = SimpleNamespace(config=cfg, registry=registry)
    jobs = {}
    tools = {}
    for name, config in cfg.jobs.items():
        job = jobs[name] = BaseJob(app, name, config)
        if config.enabled and config.expose and cfg.service.mcp.enabled and cls.mcp_enabled(job.full_name):
            tools[name] = cfg.service.mcp.tool_name(name)
    for name, s in cfg.schedules.items():
        for field, key, params in [("job", s.job, s.params), ("on_start", s.on_start, {})]:
            if not isinstance(key, str):
                continue
            if key not in jobs or jobs[key].full_name in MANAGEMENT:
                raise ValueError(f"schedules.{name}.{field}: unavailable job {key}")
            try:
                jobs[key].parse(params)
            except FlowError as exc:
                raise ValueError(f"schedules.{name}.{field}: {exc}") from None
    return tools


def compile_plan(
    cls, config, managed, *, launch=None, borrowed=None, overrides=None, source="deployment", task_only=False
):
    from .loader import selection

    config = dict(config)
    overrides = dict(overrides or {})
    choice = overrides.pop("config", config.pop("config", None))
    fileset = layers(cls, choice, launch)
    extras = [(source, config), ("CLI", overrides)]
    names = expand_environment(selection(fileset, config | overrides), "plugins")
    registry, plugins, modules = register_modules(cls)
    parts = [("builtin", "framework", resource(DEFAULT))]
    if managed:
        parts.append(("builtin", "managed", resource(MANAGED)))
    for name in plugins.resolve(names):
        parts.append((name, "plugin:" + name, plugins.activate(name)))
    for label, data in fileset + extras:
        data = copy.deepcopy(data)
        if not managed and isinstance(data.get("jobs"), dict):
            for name in ("builtin.manage_service", "builtin.manage_task"):
                data["jobs"].pop(name, None)
        parts.append(("app", label, data))
    if task_only:
        for _, _, data in parts:
            data.pop("schedules", None)
            data.pop("jobs", None)
    merged, sources = assemble(registry, parts)
    merged["plugins"] = list(names)
    merged["service"] = service_settings(cls, merged)
    cls.configure(merged, registry)
    merged["plugins"] = list(plugins.loaded)

    cfg = cls.config_model.model_validate(expand_environment(merged))
    paths = Paths.resolve(cls.app_name, cfg.workspace, launch)
    cls.validate_config(cfg, paths)
    if not managed and "daemon_client" in cfg.components:
        raise ValueError("daemon_client requires a managed service")
    tools = {}
    if not task_only:
        web_root(cls, cfg, paths.launch)
        tools = preflight(cls, cfg, registry, borrowed or {})
    registry.freeze()
    normalized = cfg.model_dump(mode="json")
    for name, job in cfg.jobs.items():
        normalized["jobs"][name]["steps"] = _case_keys(copy.deepcopy(job.steps), encode=True)
    normalized["workspace"].update(root=str(paths.workspace), instance=paths.instance, state_root=str(paths.state_root))
    payload = json.dumps(
        dict(
            config=normalized,
            mcp_tools=tools,
            bindings=plugins.bindings,
            aliases=registry.aliases,
            launch=str(paths.launch),
            sources=sources,
            versions=versions(cls, modules, plugins, plugins.bindings),
        ),
        allow_nan=False,
    )
    return RuntimePlan(cls, payload, registry, plugins, paths)
