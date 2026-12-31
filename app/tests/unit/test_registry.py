"""Registration is opt-in and local to a module, plugin and application."""

from types import ModuleType

import pytest
from reme_app import Application, BaseStep, BaseTask, FlowError, RuntimePlan, register
from reme_app.core import Registry
from reme_app.daemon.supervisor import Supervisor


@register("query")
class Query(BaseStep):
    async def execute(self, ctx):
        return self.__module__


def module(name, step="query"):
    obj = ModuleType(name)
    cls = type("Local", (Query,), {"__module__": name})
    obj.__dict__["Local"] = register(step)(cls)
    obj.__dict__["Alias"] = cls
    obj.__dict__["Unregistered"] = type("Plain", (Query,), {"__module__": name})
    obj.__dict__["Foreign"] = Query
    return obj


def test_native_registration():
    own = module("first")
    registry = Registry(own, own)
    assert registry.get("step", "query") is own.Local
    assert registry.source("step", "query") == "app"
    with pytest.raises(ValueError, match="unknown"):
        registry.get("step", "app.query")
    assert len(registry.backends("step")) == 1
    with pytest.raises(ValueError, match="duplicate"):
        registry.collect(module("second"), "app")
    registry.freeze()
    with pytest.raises(RuntimeError, match="frozen"):
        registry.add("more", Query)
    reexport = ModuleType("reexport")
    reexport.__dict__["Query"] = Query
    for item in (ModuleType("empty"), reexport):
        with pytest.raises(ValueError, match="directly"):
            Registry(item)
    with pytest.raises(TypeError, match="once"):
        register("again")(Query)
    with pytest.raises(ValueError, match="short names"):
        register("bad.name")


def test_task_help_is_reserved_for_the_cli():
    class DirectTask(BaseTask):
        direct = True

    registry = Registry()
    with pytest.raises(ValueError, match="task help"):
        registry.add("help", DirectTask)
    registry.add("help", BaseTask)
    assert registry.get("task", "help") is BaseTask


def test_backend_names_are_unique_per_kind_including_lazy_backends():
    registry = Registry()
    registry.collect(module("first"), "one")
    with pytest.raises(ValueError, match="duplicate step backend 'query' from one and two"):
        registry.collect(module("second"), "two")
    registry.add("query", BaseTask)
    registry.declare("step", "lazy", "unused", None, source="builtin")
    with pytest.raises(ValueError, match="duplicate step backend 'lazy'"):
        registry.add("lazy", Query)


def test_listing_backends_resolves_only_the_requested_kind_without_optional_sdks():
    registry = Application.plan({}, task_only=True).registry
    assert set(registry.backends("service_client")) == {"http", "mcp"}
    assert not registry.backends("agent_wrapper")
    assert {"version_step", "schedule_status_step", "manage_task_step"} <= registry.backends("step").keys()


def test_runtime_plan_is_bound_to_its_application(tmp_path):
    class Other(Application):
        pass

    # Even matching names and versions do not make two implementations interchangeable.
    plan = Application.plan({}, launch=tmp_path)
    with pytest.raises(FlowError, match="version_unavailable"):
        RuntimePlan.restore(Other, plan.payload)
    for source in (plan, RuntimePlan.restore(Application, plan.payload)):
        with pytest.raises(FlowError, match="version_unavailable"):
            Other(runtime_plan=source)
        with pytest.raises(FlowError, match="version_unavailable"):
            Supervisor(Other, source)
