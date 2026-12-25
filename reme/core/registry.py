"""Registry mapping ``(component type, backend)`` to implementation classes."""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock
from typing import Callable, NamedTuple, TypeVar

from ..enumeration import ComponentEnum, ComponentType, component_type_name
from .component import ComponentMixin

T = TypeVar("T", bound=ComponentMixin)


class _Provider(NamedTuple):
    implementation: type[ComponentMixin]
    owner: str


class ComponentRegistry:
    """Resolve named built-ins and application-local plugin backends by component type."""

    def __init__(self) -> None:
        self._providers: dict[tuple[str, str], _Provider] = {}
        self._lock = RLock()
        self._frozen = False
        self._builtins_loaded = False

    def _prepare(self) -> None:
        # Decorators populate the template during imports. Readers and plugin
        # snapshots must always observe the complete, frozen registry.
        if self is R and not self._builtins_loaded:
            self.freeze()

    def _do_register(self, cls: type[T], name: str, *, owner: str | None = None) -> type[T]:
        """Insert ``cls`` under its component type and reject ambiguous providers."""
        try:
            component_type = component_type_name(getattr(cls, "component_type", None))
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{cls.__name__} must have a non-empty string 'component_type' attribute") from exc
        if component_type == ComponentEnum.BASE:
            raise TypeError(f"{cls.__name__} must declare a non-BASE 'component_type'")
        if not name:
            raise ValueError("Component name cannot be empty")

        if owner is not None or not cls.__module__.startswith("reme."):
            self._prepare()
        key = (component_type, name)
        owner = owner or cls.__module__
        with self._lock:
            if self._frozen:
                raise RuntimeError("Component registry is frozen")
            existing = self._providers.get(key)
            if existing is not None:
                if existing.implementation is cls and existing.owner == owner:
                    return cls
                raise ValueError(
                    f"Backend '{component_type}:{name}' is provided by both '{existing.owner}' and '{owner}'",
                )
            self._providers[key] = _Provider(cls, owner)
        return cls

    def add(self, name: str, cls: type[T], *, owner: str) -> type[T]:
        """Register one explicitly owned plugin contribution."""
        return self._do_register(cls, name, owner=owner)

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        """Register a built-in under its explicit configuration name."""
        if not isinstance(name, str):
            raise TypeError("Component name must be a string")

        def decorator(cls: type[T]) -> type[T]:
            return self._do_register(cls, name)

        return decorator

    def get(self, component_type: ComponentType, name: str) -> type[ComponentMixin] | None:
        """Look up a registered class; return None if not found."""
        self._prepare()
        with self._lock:
            provider = self._providers.get((component_type_name(component_type), name))
            return provider.implementation if provider is not None else None

    def freeze(self) -> None:
        """Make this registry an immutable template for future copies."""
        if self is R and not self._builtins_loaded:
            # Import before locking: decorators may be running on another thread.
            from . import builtins  # noqa: F401

        with self._lock:
            self._frozen = True
            if self is R:
                self._builtins_loaded = True

    def copy(self) -> "ComponentRegistry":
        """Return an independent registry containing the same providers."""
        copied = ComponentRegistry()
        self._prepare()
        with self._lock:
            copied._providers = self._providers.copy()
        return copied

    @contextmanager
    def preserve(self, *, allow_mutation: bool = False) -> Iterator[None]:
        """Restore the registry after code that may register through import side effects."""
        self._prepare()
        with self._lock:
            providers = self._providers.copy()
            frozen = self._frozen
            if allow_mutation:
                self._frozen = False
            try:
                yield
            finally:
                self._providers = providers
                self._frozen = frozen


# Import-time registry for built-in implementations. Runtime code should use
# ``create_application_registry`` rather than mutate this template.
R = ComponentRegistry()


def create_application_registry() -> ComponentRegistry:
    """Return a mutable registry initialized from the frozen built-in template."""
    return R.copy()
