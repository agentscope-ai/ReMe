"""Plugin discovery and activation preserve dependency order and provider identity."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import yaml
from reme_app import Application, BaseStep, BaseTask, FlowError, RuntimePlan, register
from reme_app.plugin import PluginManager
from reme_app.services.cli import cli


@pytest.fixture
def plugins(tmp_path, monkeypatch):
    entries = {}
    monkeypatch.setattr(PluginManager, "entries", entries)

    def add(name, requires=None, *, job=None, expose=True, extra=None, dependencies=None):
        package = "demo_" + name
        path = tmp_path / package
        path.mkdir(exist_ok=True)
        jobs = {job: {"steps": [{"backend": f"{name}_query"}], "expose": expose}} if job else {}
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
        step = type("Query", (BaseStep,), {"__module__": backend})
        implementation = ModuleType(backend)
        implementation.__dict__["Query"] = register(f"{name}_query")(step)
        task = type("Report", (BaseTask,), {"__module__": backend})
        implementation.__dict__["Report"] = register(f"{name}_report")(task)
        monkeypatch.setitem(sys.modules, backend, implementation)

    return add


async def test_discovery_is_lazy_and_clashes_are_local(plugins, monkeypatch):
    plugins("a")
    plugins("bad")
    plugins("bad")
    monkeypatch.setattr("reme_app.plugin.manager.import_module", lambda _: pytest.fail("unexpected import"))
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


@pytest.mark.parametrize("order", [("one", "two"), ("two", "one")])
def test_duplicate_jobs_fail_before_start_even_if_hidden(plugins, order):
    plugins("shared")
    plugins("one", ["shared"], job="lookup")
    plugins("two", ["shared"], job="lookup", expose=False)
    with pytest.raises(ValueError, match=rf"duplicate jobs.lookup from {order[0]} and {order[1]}"):
        Application.plan({"plugins": list(order)})


@pytest.mark.parametrize(
    "defaults, path",
    [
        ({"components": {"service_client": {"default": {"backend": "http"}}}}, "components.service_client.default"),
        ({"schedules": {"daily": {"job": "poll", "interval_seconds": 60}}}, "schedules.daily"),
    ],
)
def test_duplicate_instances_and_schedules_are_rejected(plugins, defaults, path):
    for name in ("one", "two"):
        entries = {"jobs": {name: {"steps": [{"backend": f"{name}_query"}]}}, **defaults}
        if "schedules" in defaults:
            entries["schedules"] = {"daily": {"job": name, "interval_seconds": 60}}
        plugins(name, extra={"defaults": entries})
    with pytest.raises(ValueError, match=f"duplicate {path} from one and two"):
        Application.plan({"plugins": ["one", "two"]})


@pytest.mark.parametrize(("tail", "chain"), [("a", "a -> b -> c -> a"), ("missing", "a -> b -> c -> missing")])
def test_dependency_chain_precedes_import(plugins, monkeypatch, tail, chain):
    plugins("a", ["b"])
    plugins("b", ["c"])
    plugins("c", [tail])
    monkeypatch.setattr("reme_app.plugin.manager.import_module", lambda _: pytest.fail("unexpected import"))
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
    monkeypatch.setattr("reme_app.plugin.manager.import_module", lambda _: pytest.fail("unexpected import"))
    assert len(await cli(Application, ["plugin", "list"])) == 3
    with pytest.raises(ValueError, match="unrelated.*missing-library.*not installed"):
        Application(plugins=["unrelated"])
    monkeypatch.setattr("reme_app.plugin.discovery.version", lambda _: "1.0")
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


def test_explicit_plugins_preserve_application_defaults(tmp_path, monkeypatch):
    from reme_app.config.loader import locate

    class Studio(Application):
        defaults = "demo_studio:default.yaml"

    package = tmp_path / "demo_studio"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "default.yaml").write_text("plugins: [strategy]\nservice: {port: 8081}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    options = {"plugins": []}
    assert locate(Studio, options)["service"]["port"] == 8081
    plan = Studio.plan(options)
    assert plan.config.service.port == 8081
    assert plan.config.plugins == []


def test_config_layers(plugins, tmp_path):
    plugins("news", job="news_report")
    plugins("market", job="prices")
    (tmp_path / "base.yaml").write_text("plugins: [news]\nservice: {port: 1234}\n")
    (tmp_path / "extra.yaml").write_text("extends: base.yaml\nplugins: [market, news]\nservice: {port: 2345}\n")
    plan = Application.plan(
        {"config": "base.yaml,extra.yaml"},
        launch=tmp_path,
        overrides={"service": {"port": 3456}, "jobs": {"news_report": {"expose": False}}},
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
    timer = {"job": "poll", "interval_seconds": 60, field: "query_other"}
    defaults = {"jobs": {"poll": {"steps": [{"backend": "one_query"}]}}, "schedules": {"daily": timer}}
    plugins("one", ["other"], extra={"defaults": defaults})
    with pytest.raises(ValueError, match=rf"plugin:one.*schedules.daily.*{field}"):
        Application.plan({"plugins": ["one"]})
    app = Application(plugins=["other"], schedules={"daily": {"job": "query_other", "interval_seconds": 60}})
    assert app.config.schedules["daily"].job == "query_other"


async def test_schedule_pause_is_owned_by_the_original_provider(plugins):
    from unittest.mock import AsyncMock

    for name in ("one", "two"):
        defaults = {
            "jobs": {"poll": {"steps": [{"backend": f"{name}_query"}]}},
            "schedules": {"daily": {"job": "poll", "interval_seconds": 60}},
        }
        plugins(name, extra={"defaults": defaults})

    app = Application(plugins=["one"])
    app.daemon = AsyncMock()
    await app.schedules.set_paused("poll", True)
    app.daemon.set_schedule_paused.assert_awaited_once_with("one.daily", paused=True)
    for name, state in (("one", "paused"), ("two", "stopped")):
        restored = Application(plugins=[name])
        restored.daemon = AsyncMock()
        restored.daemon.schedules.return_value = {"paused": ["one.daily"], "drained": False}
        await restored.schedules.restore()
        assert restored.schedules.timers["daily"].describe()["state"] == state


def test_plan_rejects_another_host_or_replaced_distribution_before_import(plugins, monkeypatch):
    plugins("first")
    plugins("last")
    plan = Application.plan({"plugins": ["first", "last"]})

    class AnotherApp(Application):
        app_name = "another-app"

    with monkeypatch.context() as guard:
        guard.setattr("reme_app.plugin.manager.import_module", lambda _: pytest.fail("unexpected import"))
        with pytest.raises(FlowError, match="version_unavailable"):
            RuntimePlan.restore(AnotherApp, plan.payload)
        plan.plugins.entry("last").dist.name = "other-distribution"
        with pytest.raises(FlowError, match="version_unavailable"):
            RuntimePlan.restore(Application, plan.payload)
    changed = Application.plan({"plugins": ["first", "last"]})
    assert plan.snapshot("last_report") != changed.snapshot("last_report")


async def test_cli_selection_and_plan_share_host_hooks(plugins, tmp_path):
    plugins("market", job="prices")
    preset = tmp_path / "preset.yaml"
    preset.write_text("plugins: [strategy, strategy]\n")

    class Host(Application):
        @classmethod
        def select_preset(cls, options):
            return str(preset)

        @classmethod
        def select_plugins(cls, names):
            assert names in (["strategy"], [])
            return ["market"] if names else []

    assert (await cli(Host, ["plugin", "list", "name=market"]))["selected"]
    assert not (await cli(Host, ["plugin", "list", "name=market", "plugins=[]"]))["selected"]
    plan = Host.plan({})
    preset.unlink()
    restored = RuntimePlan.restore(Host, plan.payload)
    assert restored.config.plugins == ["market"]
    assert restored.registry.job_name("market.prices") == "prices"
    assert restored.registry.job_name("app.prices") is None
    assert restored.registry.job_name("prices") is None
    removed = Application.plan({"plugins": ["market"], "jobs": {"prices": None}})
    assert removed.registry.job_name("market.prices") is None
