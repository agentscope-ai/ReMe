from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from logging import Logger

from ..core.graph import ComponentGraph
from ..core.paths import Paths
from ..core.registry import Registry
from ..schema import ApplicationConfig, Request, Settings


class BaseTask:
    input_model = Request
    env: tuple[str, ...] = ()
    direct = False
    reconcile = False

    def execute(self, ctx):
        raise NotImplementedError


@dataclass
class TaskContext:
    task_id: str
    paths: Paths
    config: ApplicationConfig
    logger: Logger
    report: Callable
    check_cancelled: Callable
    registry: Registry
    settings: Settings
    task_name: str
    schedule_name: str | None = None
    request: object = None
    metadata: dict = field(default_factory=dict, init=False)

    @cached_property
    def task_dir(self):
        root = self.paths.workspace / "tasks" / self.task_name / self.task_id
        root.mkdir(parents=True, exist_ok=True)
        return root

    @cached_property
    def graph(self):
        return ComponentGraph(self, {}, lazy=True)

    def component_names(self, kind: str) -> tuple[str, ...]:
        return self.graph.names(kind)

    async def component(self, kind: str, name: str = "default"):
        return await self.graph.get(kind, name)
