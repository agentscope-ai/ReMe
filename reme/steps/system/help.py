"""Summarize each job visible to the current caller in one line."""

from ...constants import FILE_TRANSFER_JOBS
from ...core.job_scope import tool_parameters, visible_jobs
from ...schema.file_transfer import TransferRequest
from ...core.registry import R
from ..base_step import BaseStep


def _format_params(parameters: dict, no_args: str) -> str:
    props = (parameters or {}).get("properties") or {}
    if not props:
        return no_args
    required = set((parameters or {}).get("required") or [])
    parts = []
    for name, schema in props.items():
        ptype = schema.get("type", "any")
        if name in required:
            parts.append(f"{name}:{ptype}*")
        elif "default" in schema:
            parts.append(f"{name}:{ptype}={schema['default']}")
        else:
            parts.append(f"{name}:{ptype}")
    return ", ".join(parts)


@R.register("help_step")
class HelpStep(BaseStep):
    """Show the first paragraph and parameter hints for each visible job."""

    async def execute(self):
        assert self.context is not None

        lines = []
        if self.app_context is not None:
            no_args = self.prompt.get_prompt("no_args")
            for name in sorted(visible_jobs(self.app_context)):
                job = self.app_context.jobs[name]
                parameters = (
                    TransferRequest.model_json_schema() if name in FILE_TRANSFER_JOBS else tool_parameters(job, {})
                )
                # Keep multiline examples intact in the full tool description.
                summary = " ".join(job.description.partition("\n\n")[0].splitlines())
                lines.append(f"🛠️ `{name}` — {summary} 📥 {_format_params(parameters, no_args)}")

        self.logger.info(f"[{self.name}] returning {len(lines)} jobs")
        self.context.response.answer = "\n".join(lines)
        self.context.response.metadata["job_count"] = len(lines)
        return self.context.response
