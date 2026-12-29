"""Run one synchronous task tree in the current process."""

import logging
from copy import deepcopy
from pathlib import Path

from ..schema.common import FlowError, uid
from .base import TaskContext, TaskPaths


def run_task(catalog, spec, report, check_cancelled):
    paths = TaskPaths(Path(spec["workspace"]), spec["resource_dir"])
    logger = logging.getLogger(spec["versions"]["application"])

    def execute(name, args, task_id, ancestors=(), parent_id=None):
        check_cancelled()
        if name in ancestors:
            raise FlowError("task_cycle", "Task cycle: " + " -> ".join((*ancestors, name)))
        task, request = catalog.resolve(name, args, direct=spec["direct"])

        def child(target, params):
            return execute(target, params, uid(), (*ancestors, name), task_id)

        def progress(data=None, **fields):
            check_cancelled()
            value = data if data is not None else fields
            if parent_id is not None:
                value = {"task_id": task_id, "task_name": name, "parent_task_id": parent_id, "data": value}
            report(value)

        ctx = TaskContext(
            task_id=task_id,
            task_name=name,
            parent_task_id=parent_id,
            schedule_name=spec.get("schedule_name"),
            request=request,
            paths=paths,
            inputs=deepcopy(spec["inputs"]),
            logger=logger,
            report=progress,
            check_cancelled=check_cancelled,
            _run=child,
        )
        result = task().execute(ctx)
        check_cancelled()
        return result

    return execute(spec["task"], spec["args"], spec["id"])
