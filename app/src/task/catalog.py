"""Resolve only the tasks selected by the host, including inside a task process."""

import inspect
import json
from hashlib import sha256
from importlib import import_module

from pydantic import ValidationError

from .._version import __version__
from ..plugin.discovery import discover, plugin_source
from ..schema.common import FlowError
from .base import BaseTask


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


class TaskCatalog:
    def __init__(self, registry=None, *, declarations=None):
        self.types: dict[str, type[BaseTask]] = {}
        self.declarations = declarations or {}
        if registry is None:
            return
        for name, cls in registry.backends("task").items():
            if not name or "/" in name or "\\" in name or "\x00" in name or name in {".", ".."}:
                raise ValueError(f"Invalid task name: {name!r}")
            if inspect.iscoroutinefunction(cls.execute) or inspect.isasyncgenfunction(cls.execute):
                raise ValueError(f"{name}: Task.execute must be synchronous")
            self.types[name] = cls
            self.declarations[name] = {
                "module": cls.__module__,
                "class": cls.__name__,
                "source": registry.source("task", name),
            }

    def get(self, name):
        if name not in self.declarations:
            raise FlowError("not_found")
        if name not in self.types:
            # Imports are limited to the launcher's trusted declarations, never a caller's arguments.
            entry = self.declarations[name]
            cls = getattr(import_module(entry["module"]), entry["class"], None)
            if (
                not isinstance(cls, type)
                or not issubclass(cls, BaseTask)
                or cls.__module__ != entry["module"]
                or vars(cls).get("__backend_name__") != name
            ):
                raise FlowError("version_unavailable")
            self.types[name] = cls
        return self.types[name]

    def resolve(self, name, args, *, direct):
        cls = self.get(name)
        if direct and not cls.direct:
            raise FlowError("forbidden")
        try:
            return cls, cls.input_model.model_validate(args)
        except ValidationError:
            raise FlowError("invalid_request", "invalid task arguments") from None

    def describe(self, name):
        cls = self.get(name)
        return {"name": name, "parameters": cls.input_model.model_json_schema(), "direct": cls.direct}

    def commands(self):
        return {name: self.describe(name) for name, task in self.types.items() if task.direct}

    def _inputs(self, plan, name):
        versions = json.loads(plan.payload)["versions"]
        if plan.application.version != versions["version"]:
            raise FlowError("version_unavailable")
        inputs = plan.application.task_inputs(self.get(name), plan.config, plan.paths)
        if not isinstance(inputs, dict):
            raise TypeError("task_inputs must return a dictionary")
        return {
            "task": name,
            "versions": versions,
            "plugin_group": plan.application.plugin_group(),
            "declarations": self.declarations,
            "inputs": inputs,
            "workspace": str(plan.paths.workspace),
            "resource_dir": plan.paths.resource_dir,
        }

    def snapshot(self, plan, name):
        return _digest(self._inputs(plan, name))

    def prepare(self, plan, name, args, *, direct, task_id, schedule_name=None):
        _, request = self.resolve(name, args, direct=direct)
        data = self._inputs(plan, name)
        data.update(id=task_id, args=request.model_dump(mode="json"), direct=direct, schedule_name=schedule_name)
        return {**data, "snapshot": _digest(data)}

    @classmethod
    def restore(cls, spec):
        """Check the frozen inputs and plugin sources before importing any task backend."""
        versions = spec["versions"]
        if (
            versions["framework"] != __version__
            or _digest({k: v for k, v in spec.items() if k != "snapshot"}) != spec["snapshot"]
        ):
            raise FlowError("version_unavailable")
        plugins = versions["plugins"]
        if plugins:
            entries = discover(spec["plugin_group"])
            for name, expected in plugins.items():
                choices = entries.get(name, ())
                if len(choices) != 1 or plugin_source(choices[0]) != expected:
                    raise FlowError("version_unavailable")
        for entry in spec["declarations"].values():
            source, module = entry["source"], entry["module"]
            if source == "app":
                if module not in versions["modules"]:
                    raise FlowError("version_unavailable")
            elif source not in plugins or not module.startswith(plugins[source]["module"] + "."):
                raise FlowError("version_unavailable")
        catalog = cls(declarations=spec["declarations"])
        catalog.get(spec["task"])
        return catalog
