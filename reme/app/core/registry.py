"""An application owns its registry. Imports only annotate classes."""

from types import MappingProxyType, ModuleType
from typing import Callable, TypeVar

from ..schema.config import valid_component_type

T = TypeVar("T", bound=type)
_NAME = "__backend_name__"


def register(name: str) -> Callable[[T], T]:
    if not isinstance(name, str) or not name.strip() or "." in name:
        raise ValueError("backend names must be non-empty short names")

    def decorate(cls: T) -> T:
        if not isinstance(cls, type) or _NAME in vars(cls):
            raise TypeError("register each implementation class once")
        setattr(cls, _NAME, name)
        return cls

    return decorate


def _kind(cls):
    from ..components.base import BaseComponent
    from ..steps import BaseStep
    from ..task import BaseTask

    if issubclass(cls, BaseStep):
        return "step"
    if issubclass(cls, BaseTask):
        return "task"
    if issubclass(cls, BaseComponent) and valid_component_type(cls.component_type):
        return cls.component_type
    raise TypeError(f"{cls!r} must be a native component, step or task")


def resolve_name(names, key, owner=None):
    if "." in key:
        if key in names:
            return key
        raise ValueError(f"unknown reference {key}")
    if owner and f"{owner}.{key}" in names:
        return f"{owner}.{key}"
    candidates = sorted(n for n in names if n.rsplit(".", 1)[-1] == key)
    if len(candidates) != 1:
        if candidates:
            raise ValueError(f"ambiguous {key}: choose {', '.join(candidates)}")
        raise ValueError(f"unknown reference {key}")
    return candidates[0]


def public_names(names):
    """Short names are stable only when no other source declared the same name."""
    from collections import Counter

    counts = Counter(n.rsplit(".", 1)[-1] for n in names)
    return {n: (n.rsplit(".", 1)[-1] if counts[n.rsplit(".", 1)[-1]] == 1 else n) for n in names}


class Registry:
    def __init__(self, *modules):
        self._groups = {}
        self.aliases = {}
        self.factories = {}
        self._frozen = False
        for module in modules:
            self.collect(module, "app")

    def collect(self, module: ModuleType, source: str):
        if not isinstance(module, ModuleType):
            raise TypeError("backends must contain modules")
        found = False
        for cls in vars(module).values():
            if isinstance(cls, type) and cls.__module__ == module.__name__ and _NAME in vars(cls):
                self.add(vars(cls)[_NAME], cls, source=source)
                found = True
        if not found:
            raise ValueError(f"{module.__name__}: no directly declared @register classes")

    def add(self, name, cls, *, source="app"):
        if self._frozen:
            raise RuntimeError("registry frozen")
        kind = _kind(cls)
        full = f"{source}.{name}"
        if kind == "task" and cls.direct and name == "help":
            raise ValueError(f"Task {full} conflicts with the reserved CLI command 'task help'")
        group = self._groups.setdefault(kind, {})
        if full in group and group[full] is not cls:
            raise ValueError(f"duplicate {kind}:{full} from {group[full]} and {cls}")
        group[full] = cls

    def resolve(self, kind, name, owner=None):
        try:
            return resolve_name(self._groups.get(kind, {}), name, owner)
        except ValueError as exc:
            raise ValueError(f"{kind} backend: {exc}") from exc

    def get(self, kind, name):
        return self._groups.get(kind, {})[self.resolve(kind, name)]

    def component_name(self, kind, name, owner=None):
        """Resolve a declared reference without loading its component."""
        aliases = self.aliases.get("components." + kind, {})
        if "." not in name and name in aliases.values():
            return name
        return aliases[resolve_name(aliases, name, owner)]

    def full_name(self, section, name):
        aliases = self.aliases.get(section, {})
        return next((full for full, public in aliases.items() if public == name), name)

    def source(self, kind, name):
        return self.resolve(kind, name).rsplit(".", 1)[0]

    def backends(self, kind):
        group = self._groups.get(kind, {})
        return MappingProxyType({short: group[n] for n, short in public_names(group).items()})

    def freeze(self):
        self._frozen = True
