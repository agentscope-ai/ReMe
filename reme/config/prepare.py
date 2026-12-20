"""Resolve registrations and configuration without starting any resources."""

from dataclasses import dataclass

from ..core.context import ApplicationContext
from ..enumeration import ComponentEnum
from ..plugin import resolve_plugin_runtime


def prepare_context(config, *, environment=None, manager=None, managed=False):
    build = manager.build_runtime if manager else resolve_plugin_runtime
    runtime = build(config, environment=environment)
    raw = dict(runtime.config)
    if managed:
        from .loader import _CONFIG_DIR, _read_config_file

        jobs = raw.get("jobs", {})
        private = _read_config_file(_CONFIG_DIR / "_managed.yaml", environment=environment)["jobs"]
        for name in private:
            if name in jobs:
                raise ValueError(f"{name} is reserved")
        raw["jobs"] = {**jobs, **private}
    if environment is not None:
        raw.setdefault("app_name", environment.get("APP_NAME", "ReMe"))
    return ApplicationContext(registry=runtime.registry, **raw)


@dataclass(frozen=True)
class StepSpec:
    implementation: type
    backend: str
    options: dict

    def build(self, context):
        return self.implementation(backend=self.backend, app_context=context, **self.options)


def prepare_step(config, context):
    cls = context.registry.get(ComponentEnum.STEP, config.backend)
    if cls is None:
        raise ValueError(f"Unknown Step backend {config.backend!r}")
    options = cls.prepare_options(context, dict(config.model_extra or {}))
    return StepSpec(cls, config.backend, options)
