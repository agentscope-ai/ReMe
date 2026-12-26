"""Resolve registrations and configuration without starting any resources."""

from dataclasses import dataclass

from ..core.context import ApplicationContext
from ..core.dependencies import Ref
from ..enumeration import ComponentEnum
from ..plugin import resolve_plugin_runtime


def prepare_context(config, *, environment=None, manager=None, managed=False):
    build = manager.build_runtime if manager else resolve_plugin_runtime
    runtime = build(config, environment=environment)
    raw = dict(runtime.config)
    jobs = raw.get("jobs", {})
    if managed:
        from .loader import _MANAGED_CONFIG, _read_config_file

        managed_jobs = _read_config_file(_MANAGED_CONFIG, environment=environment)["jobs"]
        for name, definition in managed_jobs.items():
            overrides = jobs.get(name, {})
            if not isinstance(overrides, dict) or overrides.keys() - {"enabled", "expose"}:
                raise ValueError(f"{name} is reserved. Only enabled and expose can be configured")
            definition.update(overrides)
        raw["jobs"] = {**jobs, **managed_jobs}
    elif "restart_service" in jobs:
        # A shared config may adjust worker flags. A local call has no supervisor.
        flags = jobs["restart_service"]
        if isinstance(flags, dict) and flags.keys() <= {"enabled", "expose"}:
            raw["jobs"] = {name: job for name, job in jobs.items() if name != "restart_service"}
    if environment is not None:
        raw.setdefault("app_name", environment.get("APP_NAME", "ReMe"))
    return ApplicationContext(registry=runtime.registry, **raw)


def copy_options(value):
    """Isolate mutable YAML defaults without cloning bound components or prepared objects."""
    if isinstance(value, dict):
        return {key: copy_options(item) for key, item in value.items()}
    if isinstance(value, list):
        return [copy_options(item) for item in value]
    return value


@dataclass(frozen=True)
class StepSpec:
    implementation: type
    backend: str
    options: dict

    def build(self, context):
        return self.implementation(backend=self.backend, app_context=context, **copy_options(self.options))


def prepare_step(config, context):
    cls = context.registry.get(ComponentEnum.STEP, config.backend)
    if cls is None:
        raise ValueError(f"Unknown Step backend {config.backend!r}")
    options = dict(config.model_extra or {})
    if cls.config_keys is not None:
        for key in options.keys() - cls.config_keys:
            if not isinstance(getattr(cls, key, None), Ref):
                raise ValueError(f"Unknown {config.backend} Step setting: {key}")
    options = cls.prepare_options(context, options)
    return StepSpec(cls, config.backend, options)
