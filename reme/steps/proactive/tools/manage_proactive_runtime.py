"""Manage background Runtime identities without owning their lifecycle."""

from ..base import BaseAgentStep
from ....core.registry import R
from ....schema.proactive_agent import ManageProactiveRuntimeRequest


@R.register("manage_proactive_runtime_step")
class ManageProactiveRuntimeStep(BaseAgentStep):
    """Validate the action, then delegate reliable operations to AgentManager."""

    async def execute(self):
        request = ManageProactiveRuntimeRequest.model_validate(self.parameters())
        manager = self.agent_manager
        self.require_paths(manager.registry.directory)
        if request.action in {"create", "update", "query"}:
            self.require_paths(self.workspace_path)
        values = request.model_dump(exclude_unset=True, exclude={"action", "agent_name", "question"})
        if request.action == "list":
            definitions, runtimes, issues = await manager.discover()
            items = []
            for name in sorted(definitions.keys() | issues.keys()):
                try:
                    if name in issues:
                        raise ValueError(issues[name])
                    items.append(await runtimes[name].status(definitions[name]))
                except (OSError, ValueError, RuntimeError) as exc:
                    items.append({"agent_name": name, "error": str(exc)})
            answer = {"items": items, "total": len(items)}
        elif request.action == "create":
            answer = await manager.create({"agent_name": request.agent_name, **values})
            answer = {**await manager.status(request.agent_name), "restored": answer["restored"]}
        elif request.action == "update":
            answer = await manager.update(request.agent_name, values)
        elif request.action == "delete":
            answer = await manager.delete(request.agent_name)
        elif request.action == "status":
            answer = await manager.status(request.agent_name)
        else:
            # Leave time for the synchronous tool to return its target if the task is still busy.
            wrapper = self.agent_runtime.agent_wrapper
            wait_timeout = wrapper.kwargs.get("mcp_tool_timeout", 300) * 0.9
            reply = await self.query_reply(
                request.agent_name,
                request.question,
                run_id=request.run_id,
                wait_timeout=wait_timeout,
            )
            self.context.response.success = reply["status"] == "completed" and self.context.stream_error is None
            answer = (
                reply["result"]
                if self.context.response.success
                else self.context.stream_error or reply.get("error") or f"Task query {reply['status']}"
            )
        self.context.response.answer = answer
        return self.context.response
