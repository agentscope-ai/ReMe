"""Validated worker inputs and isolated startup environment."""

import os
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass

from ..config.plan import RuntimePlan
from ..schema import RuntimeConfig
from ..task.catalog import TaskCatalog
from .channel import encode


@contextmanager
def worker_environment(values):
    """Make synchronous plan validation use exactly the proposed environment."""
    previous = dict(os.environ)
    try:
        # A removed variable must also be absent when expanding YAML placeholders.
        for key in previous.keys() - values.keys():
            del os.environ[key]
        os.environ.update(values)
        yield
    finally:
        for key in os.environ.keys() - previous.keys():
            os.environ.pop(key, None)
        os.environ.update(previous)


@dataclass(frozen=True, repr=False)
class Launch:
    """Keep the compiled plan and the inputs that produced it together until the worker is ready."""

    plan: RuntimePlan
    config: RuntimeConfig
    catalog: TaskCatalog
    env: dict[str, str]
    cli_args: dict

    @classmethod
    def prepare(cls, application, config, env, *, cli_args=None, launch=None):
        # Reading plan.config runs validators again. Resolve it here, before restoring
        # the daemon environment, so activation only switches to a validated launch.
        with worker_environment(env):
            if isinstance(config, RuntimePlan):
                plan = config.for_application(application)
            else:
                if cli_args is None:
                    cli_args = config
                plan = application.plan(deepcopy(config), True, launch=launch, source="CLI")
            return cls(plan, plan.config, TaskCatalog(plan.registry), env.copy(), deepcopy(cli_args or {}))

    @property
    def bootstrap(self):
        cls = self.plan.application
        return {"module": cls.__module__, "name": cls.__name__, "plan": self.plan.payload}

    def worker_packet(self, worker_id, endpoint):
        return encode(self.bootstrap | {"endpoint": endpoint, "worker_id": worker_id})
