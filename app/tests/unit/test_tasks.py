"""Exercise nested tasks without a service, process launcher or component graph."""

import asyncio
import json
import os
import sys

import pytest
from reme_app import Application, BaseTask, FlowError, Registry, Request, RuntimePlan, register
from reme_app.task.catalog import TaskCatalog
from reme_app.task.runner import run_task


class Input(Request):
    value: int


@register("double")
class Double(BaseTask):
    direct = True
    input_model = Input

    def execute(self, ctx):
        assert not any(
            hasattr(ctx, key) for key in ("app", "config", "registry", "component", "component_names", "graph")
        )
        ctx.report(value=ctx.request.value)
        ctx.inputs["selected"].append("private")
        (ctx.task_dir / "value").write_text(str(ctx.request.value))
        return {
            "id": ctx.task_id,
            "parent": ctx.parent_task_id,
            "schedule": ctx.schedule_name,
            "pid": os.getpid(),
            "value": ctx.request.value * 2,
        }


@register("internal")
class Internal(BaseTask):
    def execute(self, ctx):
        return "managed"


@register("fail")
class Fail(BaseTask):
    direct = True

    def execute(self, ctx):
        raise ValueError("stage failed")


class Call(Request):
    name: str
    args: dict


@register("parent")
class Parent(BaseTask):
    direct = True
    input_model = Call

    def execute(self, ctx):
        first = ctx.run_task(ctx.request.name, args=ctx.request.args)
        second = ctx.run_task(ctx.request.name, args=ctx.request.args)
        assert ctx.inputs["selected"] == ["only"]
        assert ctx.parent_task_id is None and ctx.task_dir.name == ctx.task_id
        return [first, second]


class Demo(Application):
    backends = (sys.modules[__name__],)

    @classmethod
    def task_inputs(cls, task, config, paths):
        assert task is Parent
        return {"selected": ["only"]}


@pytest.fixture
def plan(tmp_path):
    return Demo.plan({"workspace": {"root": str(tmp_path)}, "service": {"token_env": "PRIVATE_TOKEN"}}, task_only=True)


def prepare(plan, name="double", args=None, *, direct=True):
    return TaskCatalog(plan.registry).prepare(
        plan,
        "parent",
        {"name": name, "args": {"value": 3} if args is None else args},
        direct=direct,
        task_id="root",
        schedule_name=None if direct else "hourly",
    )


def test_restored_plan_resolves_the_registered_task_before_selecting_inputs(plan):
    restored = RuntimePlan.restore(Demo, plan.payload)
    assert restored.snapshot("parent") == plan.snapshot("parent")
    with pytest.raises(FlowError, match="not_found"):
        restored.snapshot("missing")


def test_children_keep_separate_identity_inputs_and_progress(plan):
    spec = prepare(plan, direct=False)
    catalog = TaskCatalog.restore(json.loads(json.dumps(spec)))
    assert not catalog.types.keys() - {"parent"}
    reports = []
    first, second = run_task(catalog, spec, reports.append, lambda: None)
    assert len({first["id"], second["id"], "root"}) == 3
    for record, progress in zip((first, second), reports, strict=True):
        assert record["pid"] == os.getpid() and record["parent"] == "root"
        assert record["value"] == 6 and record["schedule"] == "hourly"
        saved = plan.paths.workspace / "tasks" / "double" / record["id"] / "value"
        assert saved.read_text() == "3"
        assert progress == {
            "task_id": record["id"],
            "parent_task_id": "root",
            "task_name": "double",
            "data": {"value": 3},
        }


@pytest.mark.parametrize(
    "name,args,code",
    [
        ("unknown", {}, "not_found"),
        ("internal", {}, "forbidden"),
        ("double", {"value": "bad"}, "invalid_request"),
        ("parent", {}, "task_cycle"),
    ],
)
def test_children_enforce_catalog_constraints(plan, name, args, code):
    spec = prepare(plan, name, args)
    with pytest.raises(FlowError) as error:
        run_task(TaskCatalog.restore(spec), spec, pytest.fail, lambda: None)
    assert error.value.code == code


def test_managed_task_can_call_non_direct_task(plan):
    spec = prepare(plan, "internal", {}, direct=False)
    assert run_task(TaskCatalog.restore(spec), spec, pytest.fail, lambda: None) == ["managed", "managed"]


def test_child_failure_and_cancellation_stop_the_parent(plan):
    spec = prepare(plan, "fail", {})
    with pytest.raises(ValueError, match="stage failed"):
        run_task(TaskCatalog.restore(spec), spec, pytest.fail, lambda: None)
    reports = []

    def check():
        if reports:
            raise asyncio.CancelledError()

    spec = prepare(plan)
    with pytest.raises(asyncio.CancelledError):
        run_task(TaskCatalog.restore(spec), spec, reports.append, check)
    assert len(reports) == 1


def test_task_packet_only_contains_selected_inputs_and_rejects_changes_before_import(plan, monkeypatch):
    spec = prepare(plan)
    assert spec["inputs"] == {"selected": ["only"]}
    assert "PRIVATE_TOKEN" not in json.dumps(spec)
    assert {"plan", "config", "jobs", "components"}.isdisjoint(spec)
    monkeypatch.setattr("reme_app.task.catalog.import_module", lambda _: pytest.fail("unexpected import"))
    for key, value in (("direct", False), ("args", {}), ("inputs", {}), ("declarations", {})):
        with pytest.raises(FlowError, match="version_unavailable"):
            TaskCatalog.restore({**spec, key: value})


def test_async_tasks_are_rejected_before_launch():
    class AsyncTask(BaseTask):
        async def execute(self, ctx):
            pass

    registry = Registry()
    registry.add("async", AsyncTask)
    with pytest.raises(ValueError, match="must be synchronous"):
        TaskCatalog(registry)
