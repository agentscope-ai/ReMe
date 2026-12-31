import asyncio

from ..schema import FlowError
from .dependencies import links, refs, validate_binding


class ComponentGraph:
    def __init__(self, app, *, lazy=False):
        self.app = app
        self.lazy = lazy
        self.items = {}
        self.edges = {}
        self.started = {}
        self._starting = set()
        if not lazy:
            for key in self.configured():
                self._load(key)

    def configured(self):
        yield from self.app.registry.factories
        for kind, names in self.app.config.components.items():
            for name in names:
                yield kind, name

    def names(self, kind: str) -> tuple[str, ...]:
        """List declared instances without starting them."""
        return tuple(name for group, name in self.configured() if group == kind)

    def loaded_component(self, kind: str, name: str):
        """Inspect an assembled instance, even during shutdown, without starting it."""
        return self.items.get((kind, name))

    def _load(self, key, stack=()):
        if key in self.items:
            return self.items[key]
        if key in stack:
            raise ValueError(f"component cycle {[*stack, key]}")
        kind, name = key
        params = self.app.config.components.get(kind, {}).get(name)
        factory = self.app.registry.factories.get(key)
        if params is None:
            if factory is None:
                return None
            from ..schema.config import Binding

            params = Binding(backend="default")
            obj = factory()
            cls = type(obj)
        else:
            cls = self.app.registry.get(kind, params.backend)
            path = f"components.{kind}.{name}"
            obj = cls(name=name, backend=params.backend, settings=validate_binding(cls, params, path))
        obj.app = self.app
        dependencies = []
        for attr, (target_kind, names, many) in links(cls, params, self.app.config.components):
            values = []
            for target in names:
                dep = (target_kind, target)
                value = self._load(dep, (*stack, key))
                if not isinstance(value, refs(cls)[attr].base_cls):
                    raise ValueError(f"{key}.{attr}: incompatible component {dep}")
                values.append(value)
                dependencies.append(dep)
            setattr(obj, attr, values if many else next(iter(values), None))
        self.items[key] = obj
        self.edges[key] = dependencies
        return obj

    async def start(self):
        if not self.lazy:
            for key in tuple(self.items):
                await self.get(*key)

    async def get(self, kind: str, name: str):
        """Return a running instance, starting its dependencies on demand."""
        key = kind, name
        component = self._load(key)
        if component is None:
            raise FlowError("not_found")
        if component.is_started:
            return component
        for dependency in self.edges[key]:
            await self.get(*dependency)
        # A lazy start can still be acquiring resources when shutdown begins.
        # Record completion order so nested dependencies close last.
        done = asyncio.get_running_loop().create_future()
        self._starting.add(done)
        try:
            await component.start()
            self.started[key] = component
            return component
        finally:
            self._starting.remove(done)
            done.set_result(None)

    async def close(self):
        errors = []
        cancellation = None
        while self._starting or self.started:
            try:
                if self._starting:
                    await asyncio.wait(self._starting)
                    continue
                _, component = self.started.popitem()
                await component.close()
            except asyncio.CancelledError as exc:
                cancellation = exc
            except Exception as e:
                errors.append(e)
        if cancellation:
            for error in errors:
                cancellation.add_note(f"Component shutdown failed: {error!r}")
            raise cancellation
        if errors:
            raise ExceptionGroup("component close", errors)

    async def inspect(self, req, caller):
        if self.lazy:
            for key in self.configured():
                if req.kind and req.kind != key[0]:
                    continue
                if req.action != "list" and req.name != key[1]:
                    continue
                self._load(key)
        visible = self.items

        def describe(k):
            obj = visible[k]
            return {"kind": k[0], "name": k[1], "backend": obj.backend, "started": obj.is_started}

        if req.action == "list":
            return [describe(k) for k in visible if not req.kind or k[0] == req.kind]
        k = req.kind, req.name
        if k not in visible:
            raise FlowError("not_found")
        if req.action == "get":
            return dict(describe(k), dependencies=[".".join(d) for d in self.edges[k] if d in visible])
        try:
            if self.lazy:
                await self.get(*k)
            check = visible[k].health if req.action == "health" else visible[k].stats
            return await asyncio.wait_for(check(), 3)
        except Exception:
            return {"status": "unavailable"}
