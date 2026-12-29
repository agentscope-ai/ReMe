from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from functools import cached_property
from typing import TYPE_CHECKING, Any

from ..schema import Settings

if TYPE_CHECKING:
    from ..core.application import Application
    from ..core.paths import Paths


class BaseComponent:
    component_type = "component"
    default_name: str | None = None
    default_backend = ""

    settings_model: type[Settings] = Settings
    settings: Any

    def __init__(
        self,
        *,
        name: str | None = None,
        backend: str | None = None,
        settings: Settings | dict | None = None,
        refs: Mapping[str, BaseComponent | list[BaseComponent]] | None = None,
    ) -> None:
        self.name = name or self.default_name or type(self).__name__
        self.backend = self.default_backend if backend is None else backend
        self.settings = self.settings_model.model_validate({} if settings is None else settings)
        if refs is not None and not isinstance(refs, Mapping):
            raise TypeError("refs must map reference names to components")
        self._dependencies = dict(refs) if refs is not None else {}
        self._owned = []
        self.app: Application | None = None
        self.is_started = False
        self._lock = asyncio.Lock()
        self._init()

    def _init(self) -> None:
        """Initialize local state from validated settings before dependencies are available."""

    @cached_property
    def _standalone_paths(self):
        from ..core.paths import Paths
        from ..schema.config import Workspace

        return Paths.resolve(type(self).__module__.split(".")[0], Workspace(root="."))

    @property
    def paths(self) -> Paths:
        return self.app.paths if self.app is not None else self._standalone_paths

    @property
    def logger(self) -> logging.Logger:
        return self.app.logger if self.app is not None else logging.getLogger(type(self).__module__.split(".")[0])

    async def start(self):
        async with self._lock:
            if not self.is_started:
                try:
                    if self.app is None or self._dependencies:
                        await self._inject()
                    await self._start()
                except BaseException as original:
                    for cleanup in (self._close, self._release):
                        try:
                            await cleanup()
                        except BaseException as secondary:
                            original.add_note(f"{cleanup.__name__} failed during startup rollback: {secondary!r}")
                    raise
                self.is_started = True

    async def close(self):
        async with self._lock:
            if self.is_started:
                try:
                    await self._close()
                finally:
                    self.is_started = False
                    await self._release()

    async def _start(self):
        pass

    async def _close(self):
        pass

    async def health(self):
        return {"status": "healthy" if self.is_started else "closed"}

    async def stats(self):
        return {"status": "unsupported"}

    async def _inject(self):
        from ..core.dependencies import refs

        declarations = refs(type(self))
        unknown = self._dependencies.keys() - declarations.keys()
        if unknown:
            raise ValueError(f"unknown component dependencies: {sorted(unknown)}")
        for name, ref in declarations.items():
            value = self._dependencies.get(name, [] if ref.many else None)
            if name not in self._dependencies and ref.default_factory:
                value = ref.default_factory()
                self._owned.append(value)
                await value.start()
            if value is None and ref.optional and name not in self._dependencies:
                setattr(self, name, None)
                continue
            if isinstance(value, list) != ref.many:
                raise ValueError(f"{name} requires {'a list' if ref.many else 'one component'}")
            for item in value if isinstance(value, list) else [value]:
                if not isinstance(item, ref.base_cls) or not item.is_started:
                    raise ValueError(f"{name} requires a running {ref.base_cls.__name__}")
            setattr(self, name, value)

    async def _release(self):
        errors = []
        while self._owned:
            try:
                await self._owned.pop().close()
            except BaseException as error:
                errors.append(error)
        if errors:
            raise BaseExceptionGroup("releasing component dependencies", errors)

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *exc):
        await self.close()
