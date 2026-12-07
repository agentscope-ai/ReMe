"""Return the effective application configuration."""

from hashlib import sha256
import json

from ..base_step import BaseStep, Ref
from ...components.location import BaseLocationHistory
from ...constants import DEFAULT_MEMORY_TAG_KEY
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.agent_view import ClientInfo, LocationCapability
from ...utils.redaction import redact_config

_TTS_CACHE_FIELDS = {"backend", "base_url", "model", "voice", "audio_format", "sample_rate", "parameters"}


@R.register("app_config_step")
class AppConfigStep(BaseStep):
    """Return the effective config without startup environment or secrets."""

    async def execute(self):
        assert self.context is not None
        assert self.app_context is not None

        config = self.app_context.app_config.model_dump(mode="json", exclude={"environment"})
        self.context.response.answer = redact_config(config)
        return self.context.response


@R.register("client_info_step")
class ClientInfoStep(BaseStep):
    """Publish client capabilities without exposing component configuration."""

    history = Ref(BaseLocationHistory, ComponentEnum.LOCATION, optional=True)

    async def execute(self):
        config = self.app_context.app_config
        allowlist = getattr(self.app_context.service, "jobs", None)
        jobs = sorted(
            name
            for name, job in config.jobs.items()
            if job.enabled
            and job.enable_serve
            and job.backend not in {"background", "cron"}
            and (allowlist is None or name in allowlist)
        )
        components = config.components
        store = components.get("file_store", {}).get("default")
        index_name = getattr(store, "tag_index", "default")
        index = components.get("tag_index", {}).get(index_name)
        tts = components.get("tts", {}).get("default")
        speech = tts.model_dump(include=_TTS_CACHE_FIELDS) if tts else {}
        location = self.history
        capability = (
            LocationCapability()
            if location is not None and location.available and {"location_append", "location_list"}.issubset(jobs)
            else None
        )
        self.context.response.answer = ClientInfo(
            workspace_dir=config.workspace_dir,
            timezone=config.timezone,
            resource_dir=config.resource_dir,
            daily_dir=config.daily_dir,
            digest_dir=config.digest_dir,
            project_dir=config.project_dir,
            tag_key=getattr(index, "tag_key", DEFAULT_MEMORY_TAG_KEY),
            jobs=jobs,
            asr="asr" in jobs,
            tts="tts" in jobs,
            accept_resource_uploads=getattr(self.app_context.service, "accept_resource_uploads", False),
            resource_upload_handoffs=getattr(self.app_context.service, "accept_resource_uploads", False),
            speech_revision=sha256(json.dumps(speech, sort_keys=True).encode()).hexdigest(),
            location=capability,
        ).model_dump(mode="json")
        return self.context.response
