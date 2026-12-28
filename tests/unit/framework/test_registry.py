"""Registration is opt-in and local to a module, plugin and application."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import yaml

from reme.app import Application, BaseStep, BaseTask, FlowError, RuntimePlan, register
from reme.app.core import Caller
from reme.app.core.registry import Registry
from reme.app.daemon import Supervisor
from reme.app.plugin import PluginManager
from reme.app.services.cli import cli


@register("query")
class Query(BaseStep):
    async def execute(self, ctx):
        return self.__module__


def module(name):
    obj = ModuleType(name)
    cls = type("Local", (Query,), {"__module__": name})
    obj.__dict__["Local"] = register("query")(cls)
    obj.__dict__["Alias"] = cls
    obj.__dict__["Unregistered"] = type("Plain", (Query,), {"__module__": name})
    obj.__dict__["Foreign"] = Query
    return obj


def test_native_registration():
    own = module("first")
    registry = Registry(own, own)
    assert registry.get("step", "query") is own.Local
    assert registry.get("step", "app.query") is own.Local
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


@pytest.fixture
def plugins(tmp_path, monkeypatch):
    entries = {}
    monkeypatch.setattr(PluginManager, "entries", entries)

    def add(name, requires=None, *, job=None, expose=True, extra=None, dependencies=None):
        package = "demo_" + name
        path = tmp_path / package
        path.mkdir(exist_ok=True)
        jobs = {job: {"steps": [{"backend": "query"}], "expose": expose}} if job else {}
        data = {
            "backends": ["steps"],
            "requires": requires or [],
            "defaults": {"jobs": jobs},
            **(extra or {}),
        }
        (path / "plugin.yaml").write_text(yaml.safe_dump(data))
        dist = SimpleNamespace(name=package, locate_file=tmp_path.joinpath, version="1.2", requires=dependencies)
        entries.setdefault(name, []).append(SimpleNamespace(module=package, dist=dist))
        backend = package + ".steps"
        monkeypatch.setitem(sys.modules, backend, module(backend))

    return add


async def test_discovery_is_lazy_and_clashes_are_local(plugins, monkeypatch):
    plugins("a")
    plugins("bad")
    plugins("bad")
    monkeypatch.setattr("reme.app.plugin.manager.import_module", lambda _: pytest.fail("unexpected import"))
    entries = await cli(Application, ["plugin", "list"])
    assert len(entries) == 3
    assert entries[0]["distribution"] == "demo_a"
    info = await cli(Application, ["plugin", "list", "name=a"])
    assert info["version"] == "1.2"
    assert info["distribution"] == "demo_a"
    assert not info["selected"]
    assert Application().config.plugins == []
    with pytest.raises(ValueError, match=r"duplicate plugin bad.*1\.2"):
        Application(plugins=["bad"])


@pytest.mark.parametrize("reverse", [True, False])
async def test_namespaces_and_hidden_collisions(plugins, reverse):
    plugins("shared")
    plugins("one", ["shared"], job="lookup")
    plugins("two", ["shared"], job="lookup", expose=False)
    order = ["one", "two"]
    if reverse:
        order.reverse()
    async with Application(plugins=order) as app:
        assert app.config.plugins == ["shared", *order]
        caller = Caller(protocol="http")
        with pytest.raises(FlowError, match="Ambiguous"):
            app.job_manager.get_visible("lookup", caller)
        assert app.job_manager.get_visible("two.lookup", caller) is None
        for name in order:
            assert (await app.call(name + ".lookup")).answer == "demo_" + name + ".steps"
        with pytest.raises(ValueError, match=r"one\.query.*shared\.query.*two\.query"):
            app.registry.get("step", "query")
    with pytest.raises(ValueError, match="unknown"):
        Application(plugins=["one"], jobs={"absent": {"steps": [{"backend": "two.query"}]}})


@pytest.mark.parametrize(("tail", "chain"), [("a", "a -> b -> c -> a"), ("missing", "a -> b -> c -> missing")])
def test_dependency_chain_precedes_import(plugins, monkeypatch, tail, chain):
    plugins("a", ["b"])
    plugins("b", ["c"])
    plugins("c", [tail])
    monkeypatch.setattr("reme.app.plugin.manager.import_module", lambda _: pytest.fail("unexpected import"))
    with pytest.raises(ValueError, match=chain):
        Application(plugins=["a"])


@pytest.mark.parametrize("bad", [{"defaults": {"service": {}}}, {"plugins": []}, {"requires": "a"}, {"backends": [1]}])
def test_manifest_rejects_deployment_fields(plugins, bad):
    plugins("news", extra=bad)
    with pytest.raises(ValueError, match=r"plugin\.yaml"):
        Application(plugins=["news"])


async def test_only_selected_providers_check_installed_dependencies(plugins, monkeypatch):
    plugins("unrelated", dependencies=["missing-library"])
    plugins("news", dependencies=['absent-library; extra == "dev"', "market-data>=2"])
    plugins("brief", ["news"])
    monkeypatch.setattr("reme.app.plugin.manager.import_module", lambda _: pytest.fail("unexpected import"))
    assert len(await cli(Application, ["plugin", "list"])) == 3
    with pytest.raises(ValueError, match="unrelated.*missing-library.*not installed"):
        Application(plugins=["unrelated"])
    monkeypatch.setattr("reme.app.plugin.discovery.version", lambda _: "1.0")
    with pytest.raises(ValueError, match=r"brief -> news.*market-data>=2.*installed 1.0"):
        Application(plugins=["brief"])


def test_plugin_constraints_belong_to_the_distribution(plugins):
    plugins("demo", requires=["news>=1.0"])
    with pytest.raises(ValueError, match=r"requires.*pyproject.toml"):
        Application(plugins=["demo"])


@pytest.mark.parametrize("value", ["news", "null", '[" "]', "[1]"])
async def test_plugin_list_and_config_check_require_names(value):
    for command in (["plugin", "list"], ["config", "check"]):
        with pytest.raises(ValueError, match="plugins must be a list"):
            await cli(Application, [*command, "plugins=" + value])


async def test_plugin_selection_uses_only_effective_environment(plugins, tmp_path, monkeypatch):
    plugins("market")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "test.env").write_text("DEMO_PLUGIN=market\n")
    (tmp_path / "app.yaml").write_text('plugins: ["${DEMO_PLUGIN}"]\n')
    args = ["config=app.yaml", "--env-file", "test.env"]
    assert (await cli(Application, ["plugin", "list", "name=market", *args]))["selected"]
    assert (await cli(Application, ["config", "check", *args]))["valid"]
    assert Application(config="app.yaml", plugins=[]).config.plugins == []


def test_config_layers(plugins, tmp_path):
    plugins("news", job="news_report")
    plugins("market", job="prices")
    (tmp_path / "base.yaml").write_text("plugins: [news]\nservice: {port: 1234}\n")
    (tmp_path / "extra.yaml").write_text("extends: base.yaml\nplugins: [market, news]\nservice: {port: 2345}\n")
    plan = Application.plan(
        {"config": "base.yaml,extra.yaml"},
        launch=tmp_path,
        overrides={"service": {"port": 3456}, "jobs": {"news.news_report": {"expose": False}}},
    )
    assert plan.config.plugins == ["news", "market"]
    assert not plan.config.jobs["news_report"].expose
    assert plan.config.service.port == 3456
    assert plan.explain("service.port")["source"] == "CLI"
    for selected in ([], ["market"]):
        assert Application(config="extra.yaml", launch=tmp_path, plugins=selected).config.plugins == selected
    for bad in ("", ",base.yaml", "base.yaml,", "missing.yaml"):
        with pytest.raises((ValueError, FlowError)):
            Application(config=bad, launch=tmp_path)
    (tmp_path / "base.yaml").write_text("extends: extra.yaml")
    with pytest.raises(ValueError, match="cycle"):
        Application(config="extra.yaml", launch=tmp_path)


@pytest.mark.parametrize("field", ["job", "on_start"])
def test_plugins_only_schedule_their_own_jobs(plugins, field):
    plugins("other", job="query_other")
    timer = {"job": "poll", "interval_seconds": 60, field: "other.query_other"}
    defaults = {"jobs": {"poll": {"steps": [{"backend": "query"}]}}, "schedules": {"daily": timer}}
    plugins("one", ["other"], extra={"defaults": defaults})
    with pytest.raises(ValueError, match=rf"plugin:one.*schedules.daily.*{field}"):
        Application.plan({"plugins": ["one"]})
    app = Application(plugins=["other"], schedules={"daily": {"job": "other.query_other", "interval_seconds": 60}})
    assert app.config.schedules["daily"].job == "query_other"


async def test_schedule_pause_identity_survives_alias_changes(plugins):
    from unittest.mock import AsyncMock

    for name in ("one", "two"):
        defaults = {
            "jobs": {"poll": {"steps": [{"backend": "query"}]}},
            "schedules": {"daily": {"job": "poll", "interval_seconds": 60}},
        }
        plugins(name, extra={"defaults": defaults})

    app = Application(plugins=["one"])
    app.daemon = AsyncMock()
    await app.schedules.set_paused("poll", True)
    app.daemon.set_schedule_paused.assert_awaited_once_with("one.daily", paused=True)
    for order in (["two"], ["two", "one"], ["one", "two"]):
        restored = Application(plugins=order)
        restored.daemon = AsyncMock()
        restored.daemon.schedules.return_value = {"paused": ["one.daily"], "drained": False}
        await restored.schedules.restore()
        timers = restored.schedules.timers
        if "one" in order:
            assert timers["one.daily"].describe()["state"] == "paused"
        assert timers["two.daily" if "one" in order else "daily"].describe()["state"] == "stopped"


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


def test_plan_rejects_another_host_or_replaced_distribution_before_import(plugins, monkeypatch):
    plugins("first")
    plugins("last")
    plan = Application.plan({"plugins": ["first", "last"]})

    class AnotherApp(Application):
        app_name = "another-app"

    with monkeypatch.context() as guard:
        guard.setattr("reme.app.plugin.manager.import_module", lambda _: pytest.fail("unexpected import"))
        with pytest.raises(FlowError, match="version_unavailable"):
            RuntimePlan.restore(AnotherApp, plan.payload)
        plan.plugins.entry("last").dist.name = "other-distribution"
        with pytest.raises(FlowError, match="version_unavailable"):
            RuntimePlan.restore(Application, plan.payload)
    changed = Application.plan({"plugins": ["first", "last"]})
    assert plan.snapshot("demo") != changed.snapshot("demo")
