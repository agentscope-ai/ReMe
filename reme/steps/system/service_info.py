"""Return the public fields requested by an instance client."""

from functools import cached_property
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ...constants import DEFAULT_MEMORY_TAG_KEY
from ...core.context import RuntimeContext
from ...core.job_scope import visible_jobs
from ...core.registry import R
from ...schema.client_info import ClientInfo
from ...schema.job_execution import JobExecutionStatus
from ..base_step import BaseStep
from ..location import LocationAppendStep, LocationListStep
from ..speech import TTSStep


class JobFilter(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str | None = None
    status: JobExecutionStatus | None = None
    limit: int = Field(default=20, gt=0)


class InfoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    fields: list[
        Literal[
            "workspace_dir",
            "timezone",
            "daily_dir",
            "digest_dir",
            "resource_dir",
            "project_dir",
            "tag_key",
            "jobs",
            "location",
            "speech_revision",
            "job_status",
            "launch_config",
        ]
    ] = Field(min_length=1)
    job_filter: JobFilter = Field(default_factory=JobFilter)


@R.register("service_info_step")
class ServiceInfoStep(BaseStep):
    """Compute each selected field once, in the calling transport's scope."""

    @cached_property
    def _jobs(self):
        return sorted(visible_jobs(self.app_context))

    def _step(self, name, step_type):
        if name in self._jobs:
            job = self.app_context.jobs[name]
            for cls, params in job.step_specs:
                if issubclass(cls, step_type):
                    step = cls(**params)
                    step.context = RuntimeContext(**job.kwargs)
                    return step
        return None

    def _location(self):
        append = self._step("location_append", LocationAppendStep)
        listing = self._step("location_list", LocationListStep)
        if append and listing and append.location and append.location is listing.location and append.location.available:
            return {"version": 1}
        return None

    def _speech_revision(self):
        step = self._step("tts", TTSStep)
        return step.tts.revision if step else None

    async def execute(self):
        request = InfoRequest.model_validate(self.context.arguments)
        if "job_filter" in request.model_fields_set and "job_status" not in request.fields:
            raise ValueError("job_filter requires the job_status field")
        config = self.app_context.app_config
        values = {
            "tag_key": lambda: getattr(
                config.components.get("tag_index", {}).get("default"), "tag_key", DEFAULT_MEMORY_TAG_KEY
            ),
            "jobs": lambda: self._jobs,
            "job_status": lambda: self.app_context.history.get_job_status(**request.job_filter.model_dump()),
            "location": self._location,
            "speech_revision": self._speech_revision,
            "launch_config": self.app_context.metadata.get("launch.describe", lambda: None),
        }
        answer = {
            field: values[field]() if field in values else getattr(config, field)
            for field in dict.fromkeys(request.fields)
        }
        self.context.response.answer = ClientInfo(**answer).model_dump(mode="json", exclude_unset=True)
        return self.context.response
