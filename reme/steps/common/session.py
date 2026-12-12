"""Backend-neutral session jobs; unsupported wrappers fail explicitly."""

from ...components.agent.agent_wrapper import BaseAgentWrapper
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..base_step import BaseStep


class _SessionStep(BaseStep):
    """Resolve the configured wrapper and return a typed session result as JSON."""

    operation = ""

    agent_wrapper = Ref(BaseAgentWrapper, ComponentEnum.AGENT_WRAPPER, optional=True)

    async def execute(self):
        assert self.context is not None
        if self.agent_wrapper is None:
            raise RuntimeError("Session jobs require an agent_wrapper")
        session_id = self.context.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id is required")
        try:
            result = await getattr(self.agent_wrapper, self.operation)(session_id)
        except NotImplementedError:
            self.context.response.metadata["code"] = "session_not_supported"
            raise
        self.context.response.answer = result.model_dump(mode="json")
        return self.context.response


@R.register("session_read_step")
class SessionReadStep(_SessionStep):
    """Read ordered session history."""

    operation = "read_session"


@R.register("session_status_step")
class SessionStatusStep(_SessionStep):
    """Inspect activity without waiting behind generation."""

    operation = "get_session_status"
