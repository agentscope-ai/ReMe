"""Return the effective application configuration."""

from hashlib import sha256
import json

from ...constants import DEFAULT_MEMORY_TAG_KEY
from ..base_step import BaseStep
from ...core.registry import R
from ...schema.agent_view import ClientInfo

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

    async def execute(self):
        config = self.app_context.app_config
        allowlist = getattr(self.app_context.service, "jobs", None)
        jobs = sorted(
            name
            for name, job in config.jobs.items()
            if job.enabled
            and job.enable_serve
            and job.backend != "background"
            and (allowlist is None or name in allowlist)
        )
        components = config.components
        store = components.get("file_store", {}).get("default")
        index_name = getattr(store, "tag_index", "default")
        index = components.get("tag_index", {}).get(index_name)
        tts = components.get("tts", {}).get("default")
        speech = tts.model_dump(include=_TTS_CACHE_FIELDS) if tts else {}
        self.context.response.answer = ClientInfo(
            workspace_dir=config.workspace_dir,
            timezone=config.timezone,
            resource_dir=config.resource_dir,
            daily_dir=config.daily_dir,
            digest_dir=config.digest_dir,
            tag_key=getattr(index, "tag_key", DEFAULT_MEMORY_TAG_KEY),
            jobs=jobs,
            asr="asr" in jobs,
            tts="tts" in jobs,
            accept_resource_uploads=getattr(self.app_context.service, "accept_resource_uploads", False),
            speech_revision=sha256(json.dumps(speech, sort_keys=True).encode()).hexdigest(),
        ).model_dump(mode="json")
        return self.context.response
