"""Describe the jobs visible to the current caller."""

import json

from ...constants import FILE_TRANSFER_JOBS
from ...core.job_scope import agent_tool_definition, visible_jobs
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
            default = schema["default"]
            text = default if isinstance(default, str) else json.dumps(default, ensure_ascii=False)
            parts.append(f"{name}:{ptype}={text}")
        else:
            parts.append(f"{name}:{ptype}")
    return ", ".join(parts)


@R.register("help_step")
class HelpStep(BaseStep):
    """List visible jobs or show the complete description and schema of one."""

    config_keys = frozenset()

    async def execute(self):
        assert self.context is not None

        lines = []
        if self.app_context is not None:
            no_args = self.prompt.get_prompt("no_args")
            names = sorted(visible_jobs(self.app_context))
            target = self.context.get("job")
            if target is not None:
                if target not in names:
                    raise ValueError(f"Unknown or unavailable Job: {target}")
                names = [target]
            for name in names:
                job = self.app_context.jobs[name]
                if name in FILE_TRANSFER_JOBS:
                    description, parameters = job.description, TransferRequest.model_json_schema()
                else:
                    description, parameters = agent_tool_definition(job, {})
                intro, _, detail = description.partition("\n\n")
                summary = " ".join(intro.splitlines())
                heading = f"🛠️ `{name}` — {summary} 📥 {_format_params(parameters, no_args)}"
                if target is not None:
                    schema = json.dumps(parameters, ensure_ascii=False, indent=2)
                    label = self.prompt.get_prompt("parameters")
                    lines.append(f"{heading}\n\n{detail}\n\n{label}\n\n```json\n{schema}\n```")
                    self.context.response.metadata["parameters"] = parameters
                else:
                    lines.append(heading)

        self.logger.info(f"[{self.name}] returning {len(lines)} jobs")
        self.context.response.answer = "\n".join(lines)
        self.context.response.metadata["job_count"] = len(lines)
        return self.context.response
