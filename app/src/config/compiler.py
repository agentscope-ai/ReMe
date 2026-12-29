"""Compile deployments and validate the same invariants on every restore."""

from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

from ..core.access import MANAGEMENT
from ..core.dependencies import validate_graph
from ..core.paths import Paths
from ..schema import FlowError
from .assembly import DEFAULT, MANAGED, Assembly, assemble, register_modules
from .loader import expand_mapping, layers, resource, selection, service_settings
from .plan import RuntimePlan
from .routes import Routes


def web_root(spec, cfg, launch):
    web = cfg.service.web
    if not web.enabled:
        return None
    if web.static_dir:
        root = launch / Path(web.static_dir).expanduser()
    elif spec.web_assets:
        package, name = spec.web_assets.split(":", 1)
        root = Path(str(files(package).joinpath(name)))
    else:
        raise ValueError("service.web requires web_assets or static_dir")
    root = root.resolve()
    index = (root / "index.html").resolve()
    if not index.is_relative_to(root) or not index.is_file():
        raise ValueError("service.web: build the frontend first (missing index.html)")
    return root


def preflight(cls, cfg, registry):
    from ..jobs.job import Job

    app = SimpleNamespace(config=cfg, registry=registry)
    jobs = {}
    tools = {}
    for name, config in cfg.jobs.items():
        job = jobs[name] = Job(app, name, config)
        if config.enabled and config.expose and cfg.service.mcp.enabled and cls.mcp_enabled(job.full_name):
            tools[name] = cfg.service.mcp.tool_name(name)
    for name, s in cfg.schedules.items():
        for field, key, params in [("job", s.job, s.params), ("on_start", s.on_start, {})]:
            if not isinstance(key, str):
                continue
            if key not in jobs or jobs[key].full_name in MANAGEMENT:
                raise ValueError(f"schedules.{name}.{field}: unavailable job {key}")
            try:
                jobs[key].parse(params)
            except FlowError as exc:
                raise ValueError(f"schedules.{name}.{field}: {exc}") from None
    return tools


def validate_plan(cls, cfg, paths, registry, mode):
    if mode not in {"local", "managed", "task"}:
        raise ValueError(f"Unknown runtime mode: {mode}")
    validate_graph(cfg, registry, task_only=mode == "task")
    registry.freeze()
    cls.validate_config(cfg, paths, registry=registry, mode=mode)
    if mode == "task":
        return [], {}
    web_root(cls, cfg, paths.launch)
    return Routes.compile(cls), preflight(cls, cfg, registry)


def compile_plan(cls, config, managed, *, launch=None, overrides=None, source="deployment", task_only=False):
    if managed and task_only:
        raise ValueError("a standalone task cannot run in managed mode")
    mode = "task" if task_only else "managed" if managed else "local"
    config = dict(config)
    overrides = dict(overrides or {})
    fileset = layers(cls, config | overrides, launch)
    config.pop("config", None)
    overrides.pop("config", None)
    extras = [(source, config), ("CLI", overrides)]
    names = selection(cls, fileset, config | overrides)
    registry, plugins = register_modules(cls)
    parts = [("builtin", "framework", resource(DEFAULT))]
    if managed:
        parts.append(("builtin", "managed", resource(MANAGED)))
    for name in plugins.resolve(names):
        parts.append((name, "plugin:" + name, plugins.activate(name)))
    parts.extend(("app", label, data) for label, data in fileset + extras)
    merged, sources = assemble(registry, parts)
    if not managed:
        # Ignore daemon-only options in a shared deployment, but keep locally declared Jobs.
        jobs = merged.get("jobs", {})
        for name in ("manage_service", "manage_task"):
            if name in jobs and "steps" not in jobs[name]:
                jobs.pop(name)
                registry.mutable_owners()["jobs"].pop(name)
                sources = {k: v for k, v in sources.items() if not k.startswith(f"jobs.{name}.")}

    merged["plugins"] = list(names)
    merged["service"] = service_settings(cls, merged)
    # Expand deployment inputs before the application adds literal prompt templates.
    merged = expand_mapping(merged)
    cls.configure(merged, Assembly(registry, merged, sources))
    if task_only:
        # Applications may use Job declarations to configure components. Tasks run without service Jobs.
        for section in ("schedules", "jobs"):
            merged.pop(section, None)
            registry.mutable_owners().pop(section, None)
        sources = {k: v for k, v in sources.items() if not k.startswith(("jobs.", "schedules."))}
    merged["plugins"] = list(plugins.loaded)

    cfg = cls.config_model.model_validate(merged)
    paths = Paths.resolve(cls.app_name, cfg.workspace, launch)
    routes, tools = validate_plan(cls, cfg, paths, registry, mode)
    return RuntimePlan.build(cls, cfg, paths, registry, plugins, mode, sources, routes, tools)
