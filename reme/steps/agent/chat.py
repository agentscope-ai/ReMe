"""Workspace-aware streaming chat step for the ReMe web interface."""

from ...components.agent.agent_wrapper import BaseAgentWrapper
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema import collect_reply
from ..base_step import BaseStep


@R.register("chat_step")
class ChatStep(BaseStep):
    """Stream a workspace conversation with the backend-configured prompt and tool set."""

    agent_wrapper = Ref(BaseAgentWrapper, ComponentEnum.AGENT_WRAPPER)

    async def execute(self):
        if unknown := self.context.arguments.keys() - {"query", "session_id"}:
            raise ValueError(f"Unexpected chat parameters: {sorted(unknown)}")
        query = self.context.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        wrapper_kwargs = {k: self.kwargs[k] for k in ("native_tools", "system_prompt", "job_tools") if k in self.kwargs}
        allowed = self.context.get("_allowed_paths")
        if allowed is not None:
            # Native tools do not enforce ReMe's per-request file grants.
            wrapper_kwargs.update(native_tools=False, injected_job_kwargs={"_allowed_paths": allowed})
        if "session_id" in self.context:
            session_id = self.context["session_id"]
            if not isinstance(session_id, str) or not session_id.strip():
                raise ValueError("session_id must be a nonempty string")
            wrapper_kwargs["resume"] = session_id

        result = await collect_reply(
            self.agent_wrapper.reply_stream(query, **wrapper_kwargs),
            on_chunk=self.context.add_stream_chunk,
        )
        self.context.response.success = result["status"] == "completed" and self.context.stream_error is None
        self.context.response.answer = result["result"]
        self.context.response.metadata.update(result)
        return self.context.response
