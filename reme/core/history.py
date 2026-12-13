"""Application-local execution counters and bounded, concurrent Job history."""

from datetime import datetime, timezone
from threading import Lock
from typing import TYPE_CHECKING, get_args

from ..schema import ApplicationConfig, JobExecution, JobExecutionStatus

if TYPE_CHECKING:
    from ..jobs import BaseJob


class JobHistory:
    """Track invocations against the live job catalog without retaining request objects."""

    def __init__(self, jobs: dict[str, "BaseJob"], config: ApplicationConfig):
        self.jobs = jobs
        self.config = config
        self._records: dict[str, list[JobExecution]] = {}
        self._job_counts: dict[str, int] = {}
        self._job_lock = Lock()
        self._job_execution_id = 0

    def start_job_execution(self, name: str, *, track_execution: bool = True) -> JobExecution | None:
        """Count every invocation and optionally append a running execution."""
        with self._job_lock:
            self._job_counts[name] = self._job_counts.get(name, 0) + 1
            if not track_execution:
                return None
            self._job_execution_id += 1
            execution = JobExecution(id=self._job_execution_id, started_at=datetime.now(timezone.utc))
            self._records.setdefault(name, []).append(execution)
            return execution

    def get_job_count(self, name: str) -> int:
        """Return cumulative starts, independently of tracking and history retention."""
        with self._job_lock:
            if name not in self.jobs:
                raise KeyError(f"Job '{name}' not found")
            return self._job_counts.get(name, 0)

    def finish_job_execution(
        self,
        name: str,
        execution: JobExecution,
        status: JobExecutionStatus,
        error: str | None = None,
    ) -> None:
        """Finish an execution and prune only completed records, oldest first."""
        with self._job_lock:
            execution.status = status
            execution.finished_at = datetime.now(timezone.utc)
            execution.error = error[:2000] if error else None
            if status != "failed":
                execution.failed_step = None
            execution.step_path = []
            execution.step_started_at = None
            history = self._records[name]
            completed = [record for record in history if record.status != "running"]
            limit = self.config.job_history_limit
            keep = {record.id for record in completed[-limit:]} if limit else set()
            self._records[name] = [record for record in history if record.status == "running" or record.id in keep]

    def enter_job_step(self, execution: JobExecution, name: str) -> tuple[list[str], datetime | None] | None:
        """Push a step and return the parent path and its original start time."""
        with self._job_lock:
            if execution.status != "running":
                return None
            previous = execution.step_path, execution.step_started_at
            execution.step_path = [*execution.step_path, name]
            execution.step_started_at = datetime.now(timezone.utc)
            return previous

    def leave_job_step(
        self,
        execution: JobExecution,
        previous: tuple[list[str], datetime | None],
        failed: bool,
        response_failed: bool | None = None,
    ) -> None:
        """Restore the parent; None preserves an exception path, False clears a recovered failure."""
        with self._job_lock:
            if execution.status != "running":
                return
            if failed or (response_failed and execution.failed_step is None):
                execution.failed_step = list(execution.step_path)
            elif response_failed is False:
                execution.failed_step = None
            execution.step_path, execution.step_started_at = previous

    def get_job_status(
        self,
        name: str | None = None,
        status: JobExecutionStatus | None = None,
        limit: int = 20,
    ) -> dict[str, list[dict]]:
        """Return detached JSON snapshots, newest first, including untriggered tracked jobs."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if status is not None and status not in get_args(JobExecutionStatus):
            raise ValueError(f"Invalid execution status: {status}")
        with self._job_lock:
            if name is not None:
                if name not in self.jobs and name not in self._records:
                    raise KeyError(f"Job '{name}' not found")
                names = [name]
            else:
                names = sorted(
                    self._records.keys() | {key for key, job in self.jobs.items() if job.track_execution},
                )
            result = {}
            for key in names:
                records = [
                    record
                    for record in reversed(self._records.get(key, []))
                    if status is None or record.status == status
                ]
                result[key] = [record.model_dump(mode="json") for record in records[:limit]]
            return result
