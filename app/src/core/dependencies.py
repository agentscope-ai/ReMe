from functools import lru_cache
from typing import TYPE_CHECKING, Generic, Literal, TypeVar, overload

from pydantic import ValidationError

if TYPE_CHECKING:
    from ..components.base import BaseComponent

T = TypeVar("T")
U = TypeVar("U", bound="BaseComponent")


class Ref(Generic[T]):
    @overload
    def __init__(self: "Ref[list[U]]", base_cls: type[U], *, many: Literal[True]): ...

    @overload
    def __init__(self: "Ref[U | None]", base_cls: type[U], *, optional: Literal[True]): ...

    @overload
    def __init__(
        self: "Ref[U]",
        base_cls: type[U],
        *,
        optional: Literal[False] = False,
        many: Literal[False] = False,
        default_factory=None,
    ): ...

    def __init__(self, base_cls: type[U], *, optional: bool = False, many: bool = False, default_factory=None):
        self.base_cls = base_cls
        self.kind = base_cls.component_type
        self.many = many
        self.default_factory = default_factory
        if sum((bool(many), bool(optional), default_factory is not None)) > 1:
            raise ValueError("choose one of optional, many, default_factory")
        self.optional = optional

    if TYPE_CHECKING:
        # The runtime injects an instance, leaving the class marker intact.
        @overload
        def __get__(self, instance: None, owner: type) -> "Ref[T]": ...

        @overload
        def __get__(self, instance: object, owner: type) -> T: ...

        def __get__(self, instance, owner) -> "Ref[T] | T": ...


@lru_cache(maxsize=512)
def refs(cls):
    attributes = {k: v for base in reversed(cls.__mro__) for k, v in vars(base).items()}
    return {k: v for k, v in attributes.items() if isinstance(v, Ref)}


def validate_binding(cls, binding, path):
    unknown = binding.refs.keys() - refs(cls).keys()
    if unknown:
        raise ValueError(f"{path}.refs: unknown reference {sorted(unknown)}")
    try:
        return cls.settings_model.model_validate(binding.settings)
    except ValidationError as exc:
        err = exc.errors()[0]
        field = ".".join(map(str, err["loc"]))
        raise ValueError(f"{path}.settings.{field}: {err['type']}") from None


def links(cls, binding, components):
    for attr, ref in refs(cls).items():
        if attr not in binding.refs and ref.optional and "default" not in components.get(ref.kind, {}):
            yield attr, (ref.kind, [], False)
            continue
        raw = binding.refs.get(attr, [] if ref.many else "default")
        if (ref.many and not isinstance(raw, list)) or (not ref.many and not isinstance(raw, str)):
            raise ValueError(f"refs.{attr}: expected {'a list' if ref.many else 'one name'}")
        yield attr, (ref.kind, raw if ref.many else [raw], ref.many)


def validate_graph(config, registry, *, task_only=False):
    from ..schema.config import Binding, step_bindings

    entries = {}
    bindings = []
    for kind, group in config.components.items():
        for name, b in group.items():
            cls = registry.get(kind, b.backend)
            entries[kind, name] = cls
            bindings.append(((kind, name), cls, b, f"components.{kind}.{name}"))
    for name, job in config.jobs.items():
        for path, data in step_bindings(job.steps, f"jobs.{name}.steps"):
            b = Binding.model_validate(data)
            bindings.append((None, registry.get("step", b.backend), b, path))
    # Collect shared defaults first so injection is independent of declaration order.
    origins = {}
    for _, cls, b, path in bindings:
        for attr, ref in refs(cls).items():
            factory = ref.default_factory
            key = (ref.kind, "default")
            if not factory or attr in b.refs or key in entries and key not in origins:
                continue
            if key in origins and registry.factories[key] != factory:
                raise ValueError(f"conflicting factories: {origins[key]} and {path}.refs.{attr}")
            if key not in origins:
                origins[key] = f"{path}.refs.{attr}"
                registry.factories[key] = factory
                target = factory if isinstance(factory, type) else ref.base_cls
                entries[key] = target
                bindings.append((key, target, Binding(backend="default"), origins[key]))
    edges = {}
    for key, cls, b, path in bindings:
        if key not in origins:
            settings = validate_binding(cls, b, path)
            # Direct tasks omit service Jobs.
            if key and not task_only:
                settings.validate_jobs(config.jobs, path)
        try:
            for attr, (kind, names, many) in links(cls, b, config.components):
                for index, target in enumerate(names):
                    other = kind, target
                    expected = refs(cls)[attr].base_cls
                    if other not in entries or not issubclass(entries[other], expected):
                        pos = f"[{index}]" if many else ""
                        raise ValueError(f"refs.{attr}{pos}: expected {expected.__name__} at {kind}.{target}")
                    if key:
                        edges.setdefault(key, []).append(other)
        except ValueError as exc:
            raise ValueError(f"{path}.{exc}") from exc
    visited = set()

    def visit(key, stack):
        if key in stack:
            raise ValueError(f"component cycle: {(*stack, key)}")
        if key not in visited:
            for dep in edges.get(key, ()):
                visit(dep, (*stack, key))
            visited.add(key)

    for key in edges:
        visit(key, ())
