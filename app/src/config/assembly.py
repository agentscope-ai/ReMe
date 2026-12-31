"""Register implementations and merge declarations while retaining their source."""

from dataclasses import dataclass

from ..core.registry import Registry
from ..plugin import PluginManager
from ..schema.config import Binding, step_bindings
from .loader import expand_environment, merge

DEFAULT = "reme_app:builtin/config/default.yaml"
MANAGED = "reme_app:builtin/config/managed.yaml"

# Reserve names before merging configuration. Only selected backends need their classes.
STEP_BACKENDS = {
    "help_step": "system.help",
    "version_step": "system.version",
    "health_check_step": "system.health_check",
    "schedule_status_step": "system.schedule_status",
    "manage_plugins_step": "management.plugins",
    "manage_components_step": "management.components",
    "manage_jobs_step": "management.jobs",
    "manage_service_step": "management.service",
    "manage_task_step": "management.task",
}

COMPONENT_BACKENDS = {
    "service_client": {"http": ("http", None), "mcp": ("mcp", None)},
    "agent_wrapper": {
        "codex": ("codex.wrapper", "openai_codex"),
        "claude_code": ("claude_code.wrapper", "claude_agent_sdk"),
        "agentscope": ("agentscope.wrapper", "agentscope"),
    },
    "codex_app_server": {"sdk": ("sdk", "openai_codex")},
    "anthropic_relay": {"bailian": ("bailian", None)},
    "as_llm": {
        **{
            name: (name, "agentscope")
            for name in (
                "anthropic",
                "dashscope",
                "deepseek",
                "gemini",
                "moonshot",
                "ollama",
                "openai",
                "xai",
            )
        },
        "openai_response": ("openai", "agentscope"),
    },
}


def register_modules(cls):
    registry = Registry()
    for name, path in STEP_BACKENDS.items():
        registry.declare("step", name, f"reme_app.steps.{path}", None, source="builtin")
    for kind, entries in COMPONENT_BACKENDS.items():
        for name, (path, package) in entries.items():
            registry.declare(kind, name, f"reme_app.components.{kind}.{path}", package, source="builtin")
    for module in cls.backends:
        registry.collect(module, "app")
    return registry, PluginManager(registry, cls.plugin_group())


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


def _mark(sources, tree, prefix, label):
    if not isinstance(tree, dict):
        sources[prefix] = label
        return
    sources.pop(prefix, None)
    for key, value in tree.items():
        _mark(sources, value, f"{prefix}.{key}" if prefix else str(key), label)


@dataclass
class Assembly:
    """The host can add derived components only during configuration."""

    registry: Registry
    _merged: dict
    _sources: dict

    def add_component(self, kind: str, name: str, binding: dict):
        owners = self.registry.mutable_owners()
        section = f"components.{kind}"
        path = f"{section}.{name}"
        group = self._merged.setdefault("components", {}).setdefault(kind, {})
        if name in group:
            raise ValueError(f"duplicate {path}")
        self.registry.source(kind, Binding.model_validate(binding).backend)
        group[name] = binding
        owners.setdefault(section, {})[name] = "app"
        _mark(self._sources, binding, path, "app.configure")


def assemble(registry, parts):
    """Providers declare unique names. Deployment layers configure those instances by short name."""
    declarations = registry.mutable_owners()
    sources = {}
    merged = {}

    def forget(prefix):
        for key in list(sources):
            if key == prefix or key.startswith(prefix + "."):
                del sources[key]

    for owner, label, data in parts:
        previous = dict(_entries(merged))
        for section, group in _entries(data):
            if not isinstance(group, dict):
                raise ValueError(f"{label}: {section} must be a mapping")
            owners = declarations.setdefault(section, {})
            for key, value in group.items():
                path = f"{section}.{key}"
                if not isinstance(key, str) or "." in key or not key:
                    raise ValueError(f"{label}: {section} requires short names, got {key!r}")
                if value is not None and not isinstance(value, dict):
                    raise ValueError(f"{label}: {path} must be a mapping")
                provider = owners.setdefault(key, owner)
                old = previous.get(section, {}).get(key)
                if provider != owner and owner != "app":
                    raise ValueError(f"duplicate {path} from {provider} and {owner}")
                # Settings can change without granting a different implementation the original tool's permissions.
                if provider != owner and section == "jobs" and value and "steps" in value:
                    if not old or _step_backends(value, path) != _step_backends(old, path):
                        raise ValueError(f"duplicate {path} from {provider} and {owner}")
                if value is None:
                    forget(path)
                elif section == "schedules" and owner != "app":
                    for field in ("job", "on_start"):
                        job = value.get(field)
                        if isinstance(job, str) and job not in data.get("jobs", {}):
                            raise ValueError(f"{label}: {path}.{field} must reference a job declared by {owner}")
                elif section.startswith("components.") and old and "backend" in value:
                    try:
                        same = expand_environment(old.get("backend")) == expand_environment(value["backend"])
                    except ValueError:
                        # A replaced backend may refer to a variable no longer present.
                        same = False
                    if not same:
                        old.clear()
                        forget(path)
        _mark(sources, data, "", label)
        merged = merge(merged, data)

    for section, group in _entries(merged):
        for key, value in list(group.items()):
            path = f"{section}.{key}"
            if value is None:
                forget(path)
                del declarations[section][key]
                del group[key]
                continue
            if section == "schedules":
                continue
            kind = "step" if section == "jobs" else section.partition(".")[2]
            entries = step_bindings(value.get("steps", []), path + ".steps") if kind == "step" else [(path, value)]
            for location, entry in entries:
                try:
                    backend = expand_environment(entry["backend"], location + ".backend")
                    registry.source(kind, backend)
                    entry["backend"] = backend
                except (KeyError, TypeError, ValueError) as exc:
                    field = "steps" if kind == "step" else "backend"
                    source = sources.get(f"{path}.{field}", declarations[section][key])
                    raise ValueError(f"{source}: {location}.backend: {exc}") from exc
    return merged, sources


def _step_backends(job, path):
    try:
        return [expand_environment(step["backend"]) for _, step in step_bindings(job["steps"])]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}.steps: invalid backend: {exc}") from exc
