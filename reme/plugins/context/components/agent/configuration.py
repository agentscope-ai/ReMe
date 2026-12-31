"""Compile one role per Context Agent while sharing the backend's declared dependencies."""

from reme_app.components.agent_wrapper import SESSION_RESUME_OPTIONS
from reme_app.core.agent_tools import resolve_job_tools
from reme_app.schema import Binding
from reme_app.utils import PromptHandler
from reme.core.schema.file_path import portable_filename_key, validate_portable_filename

from .context import ContextAgent


def _job_tools(name, settings, registry, jobs):
    tools = settings.get("job_tools")
    if not isinstance(tools, list) or not all(isinstance(key, str) for key in tools):
        raise ValueError(f"context_agent.{name}.job_tools must be a list of job names")
    resolved = resolve_job_tools(tools, jobs, f"context_agent.{name}")

    def enabled(full_name):
        key = registry.job_name(full_name)
        return key in resolved and jobs[key].get("enabled", True)

    if not enabled("app.read_inbox"):
        raise ValueError(f"context_agent.{name}.job_tools must include the enabled read_inbox Job")
    if settings.get("skills") and not enabled("file-system.shell"):
        raise ValueError(f"context_agent.{name}.settings.skills requires the enabled shell Job in job_tools")
    return resolved


def _template(wrappers, binding):
    name = binding.refs.get("agent_wrapper", "default")
    if not isinstance(name, str):
        raise ValueError("expected one wrapper name")
    if name not in wrappers:
        raise ValueError(f"missing wrapper {name!r}")
    return Binding.model_validate(wrappers[name]).model_dump()


def configure_agents(merged, assembly):
    components = merged["components"]
    jobs = merged.get("jobs", {})
    language = merged.get("language", "en")
    if not isinstance(language, str):
        raise ValueError("language must be a string")
    # Generated wrappers cannot become templates for subsequent roles.
    wrappers = dict(components.get("agent_wrapper", {}))
    directories = {}
    for name, raw in components["context_agent"].items():
        validate_portable_filename(name)
        directory = portable_filename_key(name)
        if directory in directories:
            raise ValueError(f"Agent directory conflict: {directories[directory]} and {name}")
        directories[directory] = name
        binding = Binding.model_validate(raw)
        agent = assembly.registry.get("context_agent", binding.backend)
        if not issubclass(agent, ContextAgent):
            continue
        resolved = _job_tools(name, binding.settings, assembly.registry, jobs)
        try:
            template = _template(wrappers, binding)
        except ValueError as exc:
            raise ValueError(f"context_agent.{name}.refs.agent_wrapper: {exc}") from exc
        key = f"context_{name}"
        prompt = PromptHandler.for_class(agent, language)
        options = template["settings"]
        for field in SESSION_RESUME_OPTIONS:
            options.pop(field, None)
        options.update(
            base_system_prompt=prompt.get_prompt("system_prompt"), job_tools=resolved, isolated=True, native_tools=False
        )
        assembly.add_component("agent_wrapper", key, template)
        raw["settings"]["job_tools"] = resolved
        raw.setdefault("refs", {})["agent_wrapper"] = key
