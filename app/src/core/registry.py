"""An application owns its registry. Imports only annotate classes."""

from importlib import import_module
from importlib.util import find_spec
from types import MappingProxyType, ModuleType
from typing import Callable, TypeVar

from ..schema.config import valid_component_type

T = TypeVar("T", bound=type)
_NAME = "__backend_name__"


def _check_name(name):
    if not isinstance(name, str) or not name.strip() or "." in name:
        raise ValueError("backend names must be non-empty short names")


def register(name: str) -> Callable[[T], T]:
    _check_name(name)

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


class Registry:
    def __init__(self, *modules):
        self._groups = {}
        self._declared = {}
        self._sources = {}
        self.owners: dict[str, dict[str, str]] | MappingProxyType[str, MappingProxyType[str, str]] = {}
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

    def _claim(self, kind, name, source):
        if self._frozen:
            raise RuntimeError("registry frozen")
        _check_name(name)
        key = kind, name
        if key in self._sources:
            raise ValueError(f"duplicate {kind} backend {name!r} from {self._sources[key]} and {source}")
        self._sources[key] = source

    def add(self, name, cls, *, source="app"):
        kind = _kind(cls)
        if kind == "task" and cls.direct and name == "help":
            raise ValueError("Task help conflicts with the reserved CLI command 'task help'")
        group = self._groups.setdefault(kind, {})
        if group.get(name) is cls and self._sources[kind, name] == source:
            return
        self._claim(kind, name, source)
        group[name] = cls

    def declare(self, kind, name, module, package, *, source):
        self._claim(kind, name, source)
        self._declared[kind, name] = module, package

    def source(self, kind, name):
        try:
            return self._sources[kind, name]
        except KeyError:
            raise ValueError(f"{kind} backend: unknown reference {name}") from None

    def get(self, kind, name):
        group = self._groups.setdefault(kind, {})
        if name not in group:
            source = self.source(kind, name)
            module, package = self._declared[kind, name]
            if package and find_spec(package) is None:
                raise ValueError(f"{kind} backend {name} requires {package}")
            # A lazy import must not register sibling backends in the running application.
            imported = Registry()
            imported.collect(import_module(module), source)
            group[name] = imported.get(kind, name)
        return group[name]

    def mutable_owners(self) -> dict[str, dict[str, str]]:
        """Only the configuration assembly may change declaration ownership."""
        if self._frozen or not isinstance(self.owners, dict):
            raise RuntimeError("registry frozen")
        return self.owners

    def full_name(self, section, name):
        """Keep the provider identity for authorization and persisted state."""
        owner = self.owners.get(section, {}).get(name, "app")
        return f"{owner}.{name}"

    def job_name(self, full_name: str) -> str | None:
        """Resolve a qualified name without checking visibility or granting permission."""
        owner, _, name = full_name.rpartition(".")
        if owner and self.owners.get("jobs", {}).get(name) == owner:
            return name
        return None

    def backends(self, kind):
        """List built-ins and loaded extensions without importing optional SDKs."""
        for (group, name), (_, package) in self._declared.items():
            if group == kind and package is None:
                self.get(kind, name)
        return MappingProxyType(self._groups.get(kind, {}))

    @property
    def frozen(self):
        return self._frozen

    def freeze(self):
        self.owners = MappingProxyType(
            {section: MappingProxyType(dict(group)) for section, group in self.owners.items()}
        )
        self.factories = MappingProxyType(self.factories)
        self._frozen = True
