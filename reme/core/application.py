"""ReMe application and its plugin-specific assembly rules."""

from collections import defaultdict
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

from pydantic import Field

from .._version import __version__
from ..app import Application
from ..app.schema import JobConfig
from .constants import FILE_TRANSFER_JOBS
from .schema.file_path import portable_filename_key
from .services import cli, http, mcp
from .services.banner import LOGO
from .settings import WorkspaceDirectories
from .workspace import lock_workspace


class ReMeSettings(WorkspaceDirectories):
    allowed_paths: list[str] | None = None
    allow_host_python: bool = Field(default=False, strict=True)
    language: str = "en"
    environment: dict[str, str] = Field(default_factory=dict)


HOST_WARNING = (
    "Python sandbox disabled. Code runs on the ReMe server with the service account's permissions "
    "and can access files outside the ReMe workspace."
)


def python_runtime(allow_host_python):
    """A broken installation is an error, never authorization for a host fallback."""
    if find_spec("wasi_python") is not None:
        return "wasi"
    try:
        version("wasi-python")
    except PackageNotFoundError:
        return "host" if allow_host_python else "disabled"
    raise ValueError("WASI Python installation is broken. Reinstall reme-ai[core].")


def _steps(job):
    # The framework validates the full configuration after application-specific fields are resolved.
    return JobConfig.model_construct(steps=job.get("steps", [])).bindings()


def _protect_inboxes(components, registry):
    """Cleanup protects all harness inboxes on the store, regardless of delivery grants."""
    if "connector-harness.harness" not in registry.aliases.get("components.resource_store", {}):
        return
    from ..plugins.connector_harness.components.inbox import HarnessInbox
    from ..plugins.connector_harness.components.store.harness import HarnessStore

    def file_system(binding):
        owner = binding["backend"].rpartition(".")[0]
        ref = binding.get("refs", {}).get("file_system", "default")
        return registry.component_name("file_system", ref, owner)

    for store in components.get("resource_store", {}).values():
        if not issubclass(registry.get("resource_store", store["backend"]), HarnessStore):
            continue
        target = file_system(store)
        store.setdefault("refs", {})["inboxes"] = [
            name
            for name, box in components.get("inbox", {}).items()
            if issubclass(registry.get("inbox", box["backend"]), HarnessInbox) and file_system(box) == target
        ]


def _subscribe(merged, aliases):
    """Intersect Inbox subscriptions with the active sources and their grants."""
    components = merged.get("components", {})
    connectors = components.get("connector", {})
    sources = {
        full: name
        for full, name in aliases.get("components.connector", {}).items()
        if name in connectors and connectors[name]["backend"].startswith("connector-harness.")
    }
    selected = defaultdict(list)
    directories = {}
    for name, box in components.get("inbox", {}).items():
        # Adding another source must never rename or share an existing Inbox directory.
        directory = portable_filename_key(name.rpartition(".")[2])
        if directory in directories:
            raise ValueError(f"Inbox directory conflict: {directories[directory]} and {name}")
        directories[directory] = name
        patterns = box.pop("subscriptions", [])
        if not isinstance(patterns, list) or not all(isinstance(k, str) for k in patterns):
            raise ValueError(f"inbox.{name}.subscriptions must be a list of connector names")
        for pattern in patterns:
            matches = [key for key in sources if pattern in (key, key.rpartition(".")[0] + ".*")]
            if not matches:
                raise ValueError(f"inbox.{name}: unknown subscription {pattern}")
            for key in matches:
                if name not in selected[key]:
                    selected[key].append(name)

    direct = "connector-harness" in merged["plugins"]
    boxes = aliases.get("components.inbox", {})
    for key, name in sources.items():
        refs = connectors[name].setdefault("refs", {})
        grants = refs.get("recipients")
        recipients = selected[key]
        if grants is not None:
            if not isinstance(grants, list) or not all(isinstance(value, str) for value in grants):
                raise ValueError(f"{key}.refs.recipients must be a list")
            allowed = {boxes.get(value, value) for value in grants}
            recipients = [box for box in recipients if box in allowed]
        refs["recipients"] = []
        for job in merged.get("jobs", {}).values():
            if not any(step.get("refs", {}).get("connector") in (key, name) for step in _steps(job)):
                continue
            if not recipients and not direct:
                job["enabled"] = False
            if job.get("enabled", True):
                refs["recipients"] = recipients


def _configure_tools(merged, aliases):
    """Agent tools are selected explicitly, independent of transport visibility."""
    components = merged.get("components", {})
    jobs = merged.get("jobs", {})
    for kind in ("context_agent", "agent_wrapper"):
        for name, binding in components.get(kind, {}).items():
            settings = binding.get("settings", {})
            if kind == "agent_wrapper" and "job_tools" not in settings:
                continue
            tools = settings.get("job_tools", [])
            if not isinstance(tools, list) or not all(isinstance(key, str) for key in tools):
                raise ValueError(f"{kind}.{name}.job_tools must be a list of job names")
            resolved = [aliases.get("jobs", {}).get(key, key) for key in tools]
            if unknown := set(resolved) - jobs.keys():
                raise ValueError(f"{kind}.{name}.job_tools: unknown Jobs {sorted(unknown)}")
            inbox = aliases.get("jobs", {}).get("context-agent.read_inbox")
            if kind == "context_agent" and (inbox not in resolved or not jobs[inbox].get("enabled", True)):
                raise ValueError(f"{kind}.{name}.job_tools must include the enabled read_inbox Job")
            settings["job_tools"] = resolved


class ReMe(Application):
    app_name = "reme"
    default_port = 2333
    version = __version__
    logo = LOGO
    defaults = "reme:builtin/config/default.yaml"
    settings_model = ReMeSettings
    cli_local_fields = {name: ("local_path",) for name in FILE_TRANSFER_JOBS}
    launch_env = (
        "LLM_API_KEY",
        "CC_LLM_API_KEY",
        "DASHSCOPE_API_KEY",
        "LLM_BASE_URL",
        "CC_LLM_BASE_URL",
        "LLM_MODEL_NAME",
        "REME_MODEL_EFFORT",
    )

    def __init__(self, **kwargs):
        self.metadata = {}
        self._workspace = ExitStack()
        super().__init__(**kwargs)

    @classmethod
    def configure(cls, merged, registry):
        _subscribe(merged, registry.aliases)
        _protect_inboxes(merged.get("components", {}), registry)
        app = merged.setdefault("app", {})
        if "allow_host_python" in merged:
            app["allow_host_python"] = merged.pop("allow_host_python")
        jobs = merged.get("jobs", {})
        for name, job in jobs.items():
            if "allowed_paths" in job:
                paths = job.pop("allowed_paths")
                for step in _steps(job):
                    settings = step.setdefault("settings", {})
                    if "allowed_paths" in settings:
                        raise ValueError(f"jobs.{name}: specify allowed_paths once on the Job")
                    settings["allowed_paths"] = paths
        aliases = registry.aliases.get("jobs", {})
        python = jobs.get(aliases.get("file-system.python"))
        runtime = "disabled"
        if python and python.get("enabled", True):
            runtime = python_runtime(app.get("allow_host_python") is True)
            if runtime == "disabled":
                if python.get("enabled") is True:
                    raise ValueError("Install reme-ai[core] on the ReMe server to enable Python.")
                python["enabled"] = False
        if "file-system.shell" in aliases:
            from reme.plugins.file_system.steps.execution import describe_execution

            describe_execution(merged, aliases, runtime, HOST_WARNING)

        if jobs:
            _configure_tools(merged, registry.aliases)

        for name in FILE_TRANSFER_JOBS:
            if jobs.get(aliases.get(name), {}).get("defaults"):
                raise ValueError(f"Transfer Job {name} does not accept defaults")

    async def _start(self):
        # Claim the workspace before any component can publish files or recover a journal.
        self._workspace.enter_context(lock_workspace(self.paths.workspace))
        if self.host_python:
            self.logger.warning(HOST_WARNING)
        await super()._start()

    async def _close(self):
        with self._workspace:
            await super()._close()

    @property
    def host_python(self):
        job = self.config.jobs.get(self.registry.aliases.get("jobs", {}).get("file-system.python"))
        return bool(job and job.enabled and self.settings.allow_host_python and python_runtime(True) == "host")

    @classmethod
    def app_settings(cls, config):
        wrappers = {
            name: binding.settings
            for name, binding in config.components.get("agent_wrapper", {}).items()
            if binding.backend == "context-agent.agentscope"
        }
        if len(wrappers) > 1:
            from ..plugins.context_agent.components.agent_wrapper.agentscope.session_store import (
                DEFAULT_SESSION_MAX_BYTES,
            )

            budgets = [options.get("session_max_bytes", DEFAULT_SESSION_MAX_BYTES) for options in wrappers.values()]
            if any(budget != budgets[0] for budget in budgets[1:]):
                raise ValueError("components.agent_wrapper: shared sessions must use the same session_max_bytes")
        return ReMeSettings.model_validate(
            dict(config.app, language=config.language, resource_dir=config.workspace.resource_dir)
        )

    @classmethod
    def stdin_field(cls, job, params):
        return cli.stdin_field(job, params)

    @classmethod
    async def cli_transfer(cls, job, params, *, client=None, app=None):
        return await cli.transfer(job, params, client=client, app=app)

    @classmethod
    def cli_render(cls, job, result, options):
        return cli.render(result, options)

    @classmethod
    def mcp_enabled(cls, full_name: str) -> bool:
        return mcp.enabled(full_name)

    def mcp_result(self, job, response):
        return mcp.result(job, response)

    async def http_response(self, job, request, caller):
        return await http.response(self, job, request, caller)
