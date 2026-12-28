"""Trusted SDK calls used to exercise grants and active batches without a model."""

from reme import ReMe
from reme.core.job_scope import tool_limits


def restart(app):
    """Reopen the same workspace with fresh components and unchanged configuration."""
    assert not app.started
    return ReMe(runtime_plan=app.runtime_plan)


def storage_components(storage, **settings):
    """Bind the file system to the selected store without changing its other defaults."""
    return {
        "storage": {storage: {"backend": storage}},
        "file_system": {"default": {"storage": storage, **settings}},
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
