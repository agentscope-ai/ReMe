"""Exercise application-owned and standalone component dependencies."""

import asyncio
import sys

import pytest
from reme_app import Application, BaseComponent, BaseStep, Ref, RuntimePlan, register


@register("source")
class Source(BaseComponent):
    component_type = "source"
    starts = 0
    closes = 0

    async def _start(self):
        self.start_context = self.paths, self.logger
        self.starts += 1
        if self.name == "offline":
            raise RuntimeError("offline")

    async def _close(self):
        self.closes += 1


@register("other")
class Other(Source):
    pass


class Parent(BaseStep):
    maybe = Ref(Source, optional=True)
    items = Ref(Source, many=True)


@register("collect")
class Collect(Parent):
    async def execute(self, ctx):
        return [self.maybe.name if self.maybe else None, [s.name for s in self.items]]


@register("first")
class First(BaseStep):
    source = Ref(Source, default_factory=Source)

    async def execute(self, ctx):
        return id(self.source)


@register("second")
class Second(First):
    source = Ref(Source, default_factory=Other)


class Standalone(BaseComponent):
    component_type = "standalone"
    source = Ref(Source, default_factory=Source)


class Demo(Application):
    backends = (sys.modules[__name__],)


def job(backend, **refs):
    return {"steps": [{"backend": backend, "refs": refs}]}


async def test_inherited_optional_many_and_explicit_errors():
    async with Demo(jobs={"read": job("collect")}) as app:
        assert (await app.call("read")).answer == [None, []]
    components = {"source": {n: {"backend": "source"} for n in ("a", "b", "offline")}}
    async with Demo(
        lazy_components=True,
        components=components,
        jobs={"read": job("collect", items=["b", "a"], maybe="a"), "fail": job("collect", maybe="offline")},
    ) as app:
        assert (await app.call("read")).answer == ["a", ["b", "a"]]
        assert not (await app.call("fail")).success
        assert (await app.call("read")).success
    for refs, pattern in [
        ({"maybe": "missing"}, "maybe"),
        ({"items": ["a", "bad"]}, r"items\[1\]"),
        ({"items": "a"}, "list"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            Demo(components=components, jobs={"read": job("collect", **refs)})


async def test_shared_factory_ownership():
    jobs = {"a": job("first"), "b": job("first")}
    async with Demo(jobs=jobs) as app:
        source = await app.graph.get("source", "default")
        assert (await app.call("a")).answer == (await app.call("b")).answer == id(source)
        await app.start()
        assert source.starts == 1
    await app.close()
    assert source.closes == 1
    jobs["b"] = job("second")
    with pytest.raises(ValueError, match="conflicting factories"):
        Demo(jobs=jobs)
    async with Demo(jobs=jobs, components={"source": {"default": {"backend": "other"}}}) as app:
        assert not app.registry.factories
        assert (await app.call("a")).answer == (await app.call("b")).answer


def test_task_plan_restores_component_dependencies_without_service_jobs():
    wrapper = {"backend": "codex", "settings": {"job_tools": ["version"]}}
    config = {"components": {"agent_wrapper": {"default": wrapper}}}
    plan = Application.plan(config, task_only=True)
    restored = RuntimePlan.restore(Application, plan.payload)
    assert not restored.config.jobs
    assert plan.registry.factories == restored.registry.factories
    assert ("codex_app_server", "default") in restored.registry.factories

    with pytest.raises(ValueError, match="unknown Jobs"):
        Application.plan({**config, "jobs": {"version": None}})


async def test_standalone_refs_require_declared_running_components():
    child = Source()
    with pytest.raises(ValueError, match="requires a running Source"):
        await Standalone(refs={"source": child}).start()
    assert child.starts == child.closes == 0
    async with child:
        with pytest.raises(ValueError, match="typo"):
            await Standalone(refs={"typo": child}).start()
        assert child.is_started


async def test_standalone_component_only_closes_its_own_dependencies():
    owner = Standalone()
    await owner.start()
    await owner.start()
    child = owner.source
    async with Standalone(refs={"source": child}) as other:
        assert other.source is child
    assert child.starts == 1
    assert child.closes == 0
    await owner.close()
    await owner.close()
    assert child.closes == 1


@register("lookup")
class Lookup(BaseStep):
    async def execute(self, ctx):
        assert ctx.component_names("source") == ("default",)
        source, default = await asyncio.gather(ctx.component("source"), ctx.component("source", "default"))
        assert source is default
        assert source.start_context == (ctx.paths, ctx.logger)
        return source.starts


async def test_lazy_lookup_uses_host_and_starts_once(tmp_path):
    async with Demo(
        workspace={"root": str(tmp_path)},
        lazy_components=True,
        components={"source": {"default": {"backend": "source"}}},
        jobs={"lookup": job("lookup")},
    ) as app:
        assert app.component_names("source") == ("default",)
        assert not app.graph.items
        result = await app.call("lookup")
        assert result.success and result.answer == 1
        assert (await app.component("source")).start_context == (app.paths, app.logger)


def test_task_plan_rejects_unknown_component_dependencies_at_compile_time():
    binding = {"backend": "source", "refs": {"missing": "default"}}
    config = {"components": {"source": {"default": binding}}}
    for task_only in (False, True):
        with pytest.raises(ValueError, match="unknown reference"):
            Demo.plan(config, task_only=task_only)
