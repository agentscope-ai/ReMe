"""Response schema for service endpoints and LLM calls."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..utils.execution import execution_data, tool_text

JOB_ERROR_METADATA_KEY = "reme.job_error"


class Response(BaseModel):
    """Standard response envelope; extra fields allowed for endpoint-specific output.

    ``answer`` is the primary tool result and must be sufficient for the next LLM action.
    ``metadata`` is auxiliary request context for programmatic clients and diagnostics.
    Base jobs record caught exception types, modules, HTTP status codes and causes
    under ``metadata["reme.job_error"]`` while retaining their error text in ``answer``.
    """

    model_config = ConfigDict(extra="allow")

    answer: str | Any = Field(default="", description="Primary response content or result data exposed to tool callers")
    success: bool = Field(default=True, description="Whether the operation succeeded")
    metadata: dict = Field(default_factory=dict, description="Auxiliary request context and diagnostics")

    def tool_content(self, result_kind="auto"):
        """Return optional display text and all previews for one tool invocation."""
        import json

        if self.success and result_kind == "image":
            return None, [self.answer]
        text = self.answer if isinstance(self.answer, str) else json.dumps(self.answer, ensure_ascii=False)
        data = execution_data(self.metadata) or {}
        if self.success and "exit_code" in data:
            text = tool_text(data)
        return text, data.get("images", []) if self.success else []
