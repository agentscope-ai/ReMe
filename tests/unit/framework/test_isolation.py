"""Exercise borrowed, optional, plural and factory-owned references."""

import asyncio
import sys

import pytest

from reme.app import Application, BaseComponent, BaseStep, Ref, TaskContext, register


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


async def test_standalone_owner_and_borrower():
    owner = Standalone()
    await owner.start()
    await owner.start()
    child = owner.source
    borrowed = Standalone(source=child)
    await borrowed.start()
    await borrowed.close()
    assert child.starts == 1
    assert child.closes == 0
    await owner.close()
    await owner.close()
    assert child.closes == 1


@register("lookup")
class Lookup(BaseStep):
    async def execute(self, ctx):
        assert ctx.component_names("source") == ("default",)
        source, qualified = await asyncio.gather(ctx.component("source"), ctx.component("source", "app.default"))
        assert source is qualified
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


async def test_task_factory_uses_task_context(tmp_path):
    app = Demo(workspace={"root": str(tmp_path)}, jobs={"first": job("first")}, lazy_components=True)
    ctx = TaskContext(
        task_name="test",
        task_id="example",
        paths=app.paths,
        logger=app.logger,
        config=app.config,
        registry=app.registry,
        settings=app.settings,
        report=lambda *_: None,
        check_cancelled=lambda: None,
    )
    assert ctx.component_names("source") == ("default",)
    assert not ctx.graph.items
    source = await ctx.component("source")
    assert source.start_context == (ctx.paths, ctx.logger)
    assert source.paths.workspace == tmp_path.resolve()
    assert not app.graph.items
    await ctx.graph.close()
    assert source.closes == 1
