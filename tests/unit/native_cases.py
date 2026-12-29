"""Trusted SDK calls used to exercise grants and active batches without a model."""

from contextlib import contextmanager

import yaml

from reme import ReMe
from reme.core.tools import tool_limits
from reme_app.components.agent_wrapper import BaseAgentWrapper


def restart(app):
    """Reopen the same workspace with fresh components and unchanged configuration."""
    assert not app.started
    return ReMe(runtime_plan=app.runtime_plan)


def collector_config(tmp_path, *, subscribe=False):
    """Build a user deployment with one local source and zero or one recipient."""
    components = {
        "resource_store": {"archive": {"backend": "harness", "settings": {"sources": ["codex"]}}},
        "connector": {
            "local_codex": {
                "backend": "codex",
                "settings": {"root": str(tmp_path / "codex")},
                "refs": {"store": "archive", "recipients": ["auto_memory"] if subscribe else []},
            }
        },
    }
    jobs = {
        "watch_codex": {"steps": [{"backend": "collect_connector_step", "refs": {"connector": "local_codex"}}]},
        "cleanup_resources": {"steps": [{"backend": "cleanup_resource_step", "refs": {"store": "archive"}}]},
    }
    if subscribe:
        components["agent_wrapper"] = {"default": {"backend": "codex"}}
        components["skill_catalog"] = {"default": {"backend": "local"}}
        components["context_agent"] = {"auto_memory": {"backend": "memory", "settings": {"job_tools": ["read_inbox"]}}}
        jobs["read_inbox"] = {"steps": [{"backend": "read_inbox_step"}], "expose": False}
    path = tmp_path / "collector.yaml"
    path.write_text(yaml.safe_dump({"plugins": ["context"], "components": components, "jobs": jobs}))
    return str(path)


def connector_components(source, **settings):
    """Override one local collector, leaving its configured recipients intact."""
    return {"connector": {f"local_{source}": {"settings": settings}}}


def storage_components(storage, **settings):
    """Bind the file system to the selected store without changing its other defaults."""
    return {
        "storage": {storage: {"backend": storage}},
        "file_system": {"default": {"refs": {"storage": storage}, "settings": settings}},
    }


async def invoke(app, job, **kwargs):
    limits = {key: kwargs.pop(key) for key in list(kwargs) if key.startswith("_")}
    token = tool_limits.set(limits)
    try:
        return await app.call(job, **kwargs)
    finally:
        tool_limits.reset(token)


def bind_component(app, component):
    """Attach the test host after construction, as the framework graph does."""
    component.app = app
    return component


@contextmanager
def bound_tool(app, job, *, name="test", **limits):
    """Grant one Job for the duration of a model-free invocation."""
    wrapper = bind_component(app, BaseAgentWrapper(name=name, settings={"job_tools": [job], "base_system_prompt": ""}))
    with wrapper._invocation({"injected_job_kwargs": limits}) as options:
        (tool,) = options["bound_tools"]
        yield tool
