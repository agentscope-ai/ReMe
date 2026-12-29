"""The same typed execution plan drives validation, streaming and ordinary calls."""

import asyncio
import sys
from datetime import date
from typing import Any, Literal

import pytest
from pydantic import Field, model_validator
from reme_app import Application, BaseComponent, BaseStep, FlowError, Ref, Request, RuntimePlan, Settings, register
from reme_app.schema import ServiceConfig


class Input(Request):
    value: Any = Field(default="default", description="Value", json_schema_extra={"description_zh": "值"})
    days: int | None = Field(default=None, gt=0)
    cursor: str | None = None

    @model_validator(mode="after")
    def check(self):
        if self.days is not None and self.cursor is not None:
            raise ValueError("incompatible")
        return self


class A(Request):
    action: Literal["a"]
    x: int


class B(Request):
    action: Literal["b"]
    y: str


@register("union")
class Union(BaseStep):
    input_model = A | B

    async def execute(self, ctx):
        return ctx.request.model_dump()


@register("read")
class Read(BaseStep):
    input_model = Input

    async def execute(self, ctx):
        ctx.app.calls += 1
        ctx.values["key"] = ctx.request.value
        ctx.metadata["read"] = True
        await ctx.emit(ctx.request.value)
        return ctx.request.value


class WriteOptions(Settings):
    key: str
    delay: float = 0
    target: Literal["values", "metadata"] = "values"


@register("write")
class Write(BaseStep):
    settings_model = WriteOptions

    async def execute(self, ctx):
        await asyncio.sleep(self.settings.delay)
        key = self.settings.key
        getattr(ctx, self.settings.target)[key] = key
        return key


@register("finish")
class Finish(BaseStep):
    async def execute(self, ctx):
        return ctx.values


@register("fail")
class Fail(BaseStep):
    async def execute(self, ctx):
        await asyncio.sleep(0.01)
        raise FlowError("example")


@register("wait")
class Wait(BaseStep):
    async def execute(self, ctx):
        ctx.app.started_step.set()
        try:
            await ctx.app.release.wait()
        finally:
            ctx.app.cleaned.set()
        return 1


@register("invalid")
class Invalid(BaseStep):
    async def execute(self, ctx):
        return object()


class Demo(Application):
    backends = (sys.modules[__name__],)

    def __init__(self, **kw):
        super().__init__(**kw)
        self.calls = 0
        self.started_step = asyncio.Event()
        self.cleaned = asyncio.Event()
        self.release = asyncio.Event()


async def test_mcp_visibility_is_compiled_for_discovery_help_and_calls():
    from reme_app.core import Caller

    class NoTransfer(Demo):
        @classmethod
        def mcp_enabled(cls, full_name):
            return full_name != "builtin.version"

    config = {
        "jobs": {"sample": {"steps": [{"backend": "read"}]}},
        "service": {"mcp": {"prefix": "demo_"}},
    }
    plan = NoTransfer.plan(config)
    assert set(plan.explain()["mcp"]) == {"demo_sample", "demo_help", "demo_health_check"}
    for source in (plan, RuntimePlan.restore(NoTransfer, plan.payload)):
        async with NoTransfer(runtime_plan=source, scope=Caller("admin", "mcp")) as app:
            assert {row["name"] for row in (await app.call("help")).answer} == {"sample", "help", "health_check"}
            assert not (await app.call("help", name="version")).success
            assert not (await app.call("version")).success
            assert (await app.call("sample")).success
        async with NoTransfer(runtime_plan=source, scope=Caller("admin", "http")) as app:
            assert (await app.call("version")).success
            assert not (await app.call("builtin.version")).success


def test_management_controls_require_the_builtin_source():
    with pytest.raises(ValueError, match="duplicate job"):
        Demo.plan({"jobs": {"manage_jobs": {"steps": [{"backend": "read"}]}}})
    with pytest.raises(ValueError, match="requires job"):
        Demo.plan({"jobs": {"other": {"steps": [{"backend": "manage_service_step"}]}}}, managed=True)
    with pytest.raises(ValueError, match="unavailable job"):
        Demo.plan({"schedules": {"bad": {"job": "manage_jobs", "interval_seconds": 10, "params": {"action": "list"}}}})


def deployment(*steps, **settings):
    return {"jobs": {"sample": {"steps": [{"backend": s} if isinstance(s, str) else s for s in steps], **settings}}}


def write(key, **options):
    return {"backend": "write", "settings": {"key": key, **options}}


@pytest.mark.parametrize("value", [None, False, 0, [], {}, "  "])
async def test_falsy_values_are_not_missing(value):
    async with Demo(**deployment("read", defaults={"value": "job"}), language="zh") as app:
        assert (await app.call("sample")).answer == "job"
        result = await app.call("sample", value=value)
        assert result.success
        assert result.answer == value
        assert result.metadata["read"]
        assert type(result.answer) is type(value)
        schema = (await app.call("help", name="sample")).answer["parameters"]
        assert schema["properties"]["value"]["default"] == "job"
        assert schema["properties"]["value"]["description"] == "值"
        for args in ({"extra": False}, {"days": 0}, {"days": 1, "cursor": "s"}):
            assert not (await app.call("sample", **args)).success
        assert app.calls == 2


async def test_defaults_conflicts_and_union():
    with pytest.raises(ValueError, match="conflicting"):
        Demo(**deployment("read", "union"))
    with pytest.raises(ValueError, match="defaults"):
        Demo(**deployment("read", defaults={"days": -1}))
    async with Demo(**deployment("union")) as app:
        assert (await app.call("sample", action="a", x=3)).answer == {"action": "a", "x": 3}
        assert not (await app.call("sample", action="a", y="x")).success
        assert (await app.call("sample", action="b", y="s")).answer["y"] == "s"
    async with Demo(**deployment("finish")) as app:
        assert not (await app.call("sample", extra=True)).success
    async with Demo(**deployment("invalid")) as app:
        assert not (await app.call("sample")).success


@pytest.mark.parametrize("reverse", [False, True])
async def test_parallel_order_and_isolation(reverse):
    branches = [
        write("left", delay=0.01 if reverse else 0),
        write("right", delay=0 if reverse else 0.01),
        write("meta", target="metadata"),
    ]
    async with Demo(**deployment("read", {"parallel": branches}, "finish")) as app:
        result = await app.call("sample")
        assert result.answer == {"key": "default", "left": "left", "right": "right"}
        assert result.metadata["meta"] == "meta"


@pytest.mark.parametrize("target", ["metadata", "values"])
async def test_parallel_conflict_is_atomic(target):
    branch = write("shared", target=target)
    async with Demo(**deployment({"parallel": [write("other", target="metadata"), branch, branch]}, "read")) as app:
        result = await app.call("sample")
        assert not result.success
        assert "other" not in result.metadata
        assert app.calls == 0
        msg = result.metadata["error"]["message"]
        assert "parallel[1]" in msg
        assert "parallel[2]" in msg


@pytest.mark.parametrize("cancel", [False, True])
async def test_no_unfinished_siblings(cancel):
    branches = [{"backend": "wait"}, {"backend": "wait" if cancel else "fail"}]
    async with Demo(**deployment({"parallel": branches}, "read")) as app:
        task = asyncio.create_task(app.call("sample"))
        await asyncio.wait_for(app.started_step.wait(), 1)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert not (await task).success
        assert app.cleaned.is_set()
        assert app.calls == 0


async def test_typed_switch_round_trip():
    switch = {
        "switch": "key",
        "cases": {True: [write("yes")], "true": [write("text")], False: [{"backend": "fail"}]},
        "default": [write("other")],
    }
    plan = Demo.plan(deployment("read", switch))
    for runtime in (plan, RuntimePlan.restore(Demo, plan.payload)):
        async with Demo(runtime_plan=runtime) as app:
            for value, expected in [(True, "yes"), ("true", "text"), ("unknown", "other")]:
                assert (await app.call("sample", value=value)).answer == expected
            assert not (await app.call("sample", value=False)).success
    async with Demo(**deployment(switch)) as app:
        assert (await app.call("sample")).metadata["error"]["code"] == "missing_value"
    del switch["default"]
    async with Demo(**deployment("read", switch, "finish")) as app:
        assert (await app.call("sample", value="new")).answer == {"key": "new"}


@pytest.mark.parametrize("private", [True, False])
async def test_exposure_is_independent_from_enablement(private):
    async with Demo(**deployment("read", enabled=private, expose=not private)) as app:
        assert (await app.call("sample")).success == private
        assert not any(row["name"] == "sample" for row in app.runtime_plan.explain().get("jobs", []))
        assert "sample" not in app.runtime_plan.explain()["http"]


@pytest.mark.parametrize("cancel", [False, True])
async def test_sdk_disconnect(cancel):
    async with Demo(**deployment("read", "wait", cancel_on_disconnect=cancel)) as app:
        stream = app.stream("sample")
        assert (await anext(stream)).event == "data"
        await app.started_step.wait()
        await stream.aclose()
        assert app.cleaned.is_set() == cancel
        app.release.set()
        await asyncio.wait_for(app.cleaned.wait(), 1)
        assert app.calls == 1


async def test_default_discriminator_only_applies_to_matching_branch():
    from jsonschema import validate
    from reme_app.schema import Actions

    class Listing(Request):
        action: Literal["list"]
        limit: int = 3

    model = Actions("Menu", list=Listing, get={"item": int})
    with pytest.raises(ValueError, match="Expected"):
        Actions("Bad", other=Listing)
    assert model.validate({"action": "list"}).limit == 3
    async with Demo(jobs={"manage_jobs": {"defaults": {"action": "list"}, "expose": True}}) as app:
        schema = (await app.call("help", name="manage_jobs")).answer["parameters"]
        validate({}, schema)
        validate({"action": "get", "name": "help"}, schema)
        assert (await app.call("manage_jobs")).success
        assert (await app.call("manage_jobs", action="get", name="help")).success


async def test_job_details_do_not_return_resolved_settings():
    async with Demo(**deployment(write("private-value"))) as app:
        result = await app.call("manage_jobs", action="get", name="sample")
        assert result.success
        assert result.answer["steps"] == ["write"]
        assert "private-value" not in result.model_dump_json()


@pytest.mark.parametrize("field", ["", 42, ["key"]])
def test_switch_needs_a_field_name(field):
    with pytest.raises(ValueError, match="switch"):
        Demo.plan(deployment({"switch": field, "cases": {True: [write("yes")]}}))


async def test_parallel_write_of_original_value_still_conflicts():
    async with Demo(**deployment("read", {"parallel": [write("key"), write("key")]})) as app:
        result = await app.call("sample", value="key")
        assert result.metadata["error"]["code"] == "conflicting_writes"


def test_null_clears_cron_and_cli_retains_false_and_zero(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("""jobs:
  sample:
    steps:
      - backend: read
    defaults:
      value: [base]
schedules:
  report:
    job: sample
    cron: "0 0 * * *"
    on_start: true
    coalesce_seconds: 5
""")
    plan = Demo.plan(
        {"config": str(base)},
        overrides={
            "jobs": {"sample": {"defaults": {"value": []}, "expose": False}},
            "schedules": {"report": {"cron": None, "interval_seconds": 60, "on_start": False, "coalesce_seconds": 0}},
        },
    )
    assert plan.config.schedules["report"].cron is None
    assert not plan.config.schedules["report"].on_start
    assert plan.config.schedules["report"].coalesce_seconds == 0
    assert plan.config.jobs["sample"].defaults["value"] == []
    assert not plan.config.jobs["sample"].expose
    assert plan.explain("schedules.report.cron")["source"] == "CLI"
    assert plan.explain("jobs.sample.steps")["source"] == str(base.resolve())
    assert not list(tmp_path.glob(".application*"))


async def test_nested_field_defaults_leave_child_untouched():
    from jsonschema import validate
    from reme_app.schema import Actions

    class Nested(Request):
        days: int

    class ListAction(Request):
        action: Literal["list"]
        limit: Nested

    actions = Actions("NestedActivity", list=ListAction, get={"item": int})
    validate({"action": "list", "limit": {"days": 7}}, actions.schema())


def test_management_jobs_are_managed_and_private():
    class Other(Application):
        app_name = "other"

    assert Other.defaults is None
    assert Other.logo == ""
    assert Other.plugin_group() == "other.plugins"
    assert set(Application.plan({}).explain()["http"]) == {"help", "version", "health_check"}
    assert "manage_service" not in Application().config.jobs
    plan = Application.plan({"jobs": {"manage_service": {"expose": True}}}, managed=True)
    assert "manage_service" in plan.explain()["http"]
    assert "manage_task" not in plan.explain()["http"]
    assert "manage_task" in plan.config.jobs


def test_service_configuration_and_client_urls():
    with pytest.raises(ValueError, match=r"service\.backend"):
        Application(service={"backend": "mcp"})
    assert ServiceConfig(token_env="TEST_TOKEN").client_url == "http://127.0.0.1:8080"
    assert ServiceConfig(token_env="TEST_TOKEN", host="0.0.0.0", port=9090).client_url == "http://127.0.0.1:9090"
    for host in ("::", "[::]", "::1", "[::1]"):
        assert ServiceConfig(token_env="TEST_TOKEN", host=host).client_url == "http://[::1]:8080"


@register("source")
class Source(BaseComponent):
    component_type = "source"


@register("optional_source")
class OptionalSource(BaseStep):
    source = Ref(Source, optional=True)

    async def execute(self, ctx):
        return self.source is None


@register("fallback_source")
class FallbackSource(BaseStep):
    source = Ref(Source, default_factory=Source)

    async def execute(self, ctx):
        return self.source is ctx.app.loaded_component("source")


@pytest.mark.parametrize("backend", ["optional_source", "fallback_source"])
async def test_removing_default_releases_implicit_refs_but_not_explicit_refs(backend):
    cfg = {**deployment(backend), "components": {"source": {"default": {"backend": "source"}}}}
    overrides = {"components": {"source": {"default": None}}}
    plan = Demo.plan(cfg, overrides=overrides)
    for current in (plan, RuntimePlan.restore(Demo, plan.payload)):
        assert not current.registry.owners["components.source"]
        async with Demo(runtime_plan=current) as app:
            assert (await app.call("sample")).answer is True
    cfg["jobs"]["sample"]["steps"][0]["refs"] = {"source": "default"}
    with pytest.raises(ValueError, match="refs.source"):
        Demo.plan(cfg, overrides=overrides)


class DaySettings(Settings):
    day: date


@register("on_day")
class OnDay(BaseStep):
    settings_model = DaySettings

    async def execute(self, ctx):
        return self.settings.day.isoformat()


async def test_yaml_dates_and_typed_switch_keys_survive_the_same_snapshot(tmp_path):
    path = tmp_path / "day.yaml"
    path.write_text("""jobs:
  sample:
    steps:
      - backend: read
      - switch: key
        cases:
          true: [{backend: on_day, settings: {day: 2026-12-28}}]
          "true": [{backend: on_day, settings: {day: "2026-12-29"}}]
""")
    plan = Demo.plan({"config": str(path)})
    path.unlink()
    async with Demo(runtime_plan=RuntimePlan.restore(Demo, plan.payload)) as app:
        assert (await app.call("sample", value=True)).answer == "2026-12-28"
        assert (await app.call("sample", value="true")).answer == "2026-12-29"


@pytest.mark.parametrize("mode", ["local", "managed", "task"])
def test_restore_validates_the_original_mode_without_reassembling(mode):
    stages = []

    class Host(Demo):
        @classmethod
        def configure(cls, merged, assembly):
            stages.append("configure")
            assembly.add_component("source", "extra", {"backend": "source"})

        @classmethod
        def validate_config(cls, config, paths, *, registry, mode):
            assert registry.frozen
            assert registry.get("source", config.components["source"]["extra"].backend) is Source
            stages.append(mode)

    plan = Host.plan({}, managed=mode == "managed", task_only=mode == "task")
    restored = RuntimePlan.restore(Host, plan.payload)
    assert stages == ["configure", mode, mode]
    assert restored.mode == mode
    assert restored.explain("components.source.extra.backend")["source"] == "app.configure"


async def test_generated_names_are_unique_and_lookup_does_not_load():
    captured = []

    class Host(Demo):
        @classmethod
        def configure(cls, merged, assembly):
            assembly.add_component("source", "extra", {"backend": "source"})
            captured.append(assembly)

    with pytest.raises(ValueError, match="duplicate components.source.extra"):
        Host(components={"source": {"extra": {"backend": "source"}}})
    async with Host(lazy_components=True) as app:
        with pytest.raises(RuntimeError, match="frozen"):
            captured[0].add_component("source", "another", {"backend": "source"})
        assert app.loaded_component("source", "extra") is None
        instance = await app.component("source", "extra")
        assert app.loaded_component("source", "extra") is instance
    assert app.loaded_component("source", "extra") is instance
    assert not instance.is_started


def test_nested_step_error_includes_the_exact_branch():
    step = {"backend": "optional_source", "refs": {"source": "unknown"}}
    branch = {"switch": "key", "cases": {"yes": [{"parallel": [write("ok"), step]}]}}
    with pytest.raises(ValueError, match=r"jobs.sample.steps\[1\].cases.yes\[0\].parallel\[1\].refs.source"):
        Demo.plan(deployment("read", branch))
