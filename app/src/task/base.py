"""Synchronous tasks and the inputs owned by a single invocation."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from logging import Logger
from pathlib import Path

from ..schema import Request


class BaseTask:
    input_model = Request
    env: tuple[str, ...] = ()
    direct = False
    reconcile = False

    def execute(self, ctx):
        raise NotImplementedError


@dataclass(frozen=True)
class TaskPaths:
    workspace: Path
    resource_dir: str

    @property
    def resource(self) -> Path:
        return self.workspace / self.resource_dir


@dataclass(frozen=True, kw_only=True)
class TaskContext:
    task_id: str
    task_name: str
    request: Request
    paths: TaskPaths
    inputs: dict
    logger: Logger
    report: Callable
    check_cancelled: Callable
    _run: Callable = field(repr=False)
    schedule_name: str | None = None
    parent_task_id: str | None = None

    @cached_property
    def task_dir(self) -> Path:
        root = self.paths.workspace / "tasks" / self.task_name / self.task_id
        root.mkdir(parents=True, exist_ok=True)
        return root

    def run_task(self, name: str, *, args: dict):
        """Run another registered task synchronously, returning its business result."""
        return self._run(name, args)
