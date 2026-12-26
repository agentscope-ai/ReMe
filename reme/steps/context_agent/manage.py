"""Manage the Context Agents loaded by this application."""

from importlib.resources import files

import yaml

from ...components.context_agent import ContextAgent, ContextRun, ProjectContextAgent
from ...components.file_system import CallScope
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..file_system._base import ScopedStep


async def _status(agent: ContextAgent) -> dict:
    inbox = agent.inbox
    control = inbox.control
    return {
        "agent_name": agent.name,
        "enabled": control.enabled,
        "running": control.running is not None,
        "has_pending": await inbox.has_pending(),
    }


@R.register("manage_agent_step")
class ManageAgentStep(ScopedStep):
    config_keys = frozenset({"agent_names"})

    @classmethod
    def get_default_parameters(cls):
        definition = yaml.safe_load(files(__package__).joinpath("manage.yaml").read_text(encoding="utf-8"))
        return definition["manage_agent_parameters"]

    def _agents(self):
        agents = self.app_context.components.get(ComponentEnum.CONTEXT_AGENT, {})
        if "agent_names" in self.kwargs:
            allowed = self.kwargs["agent_names"]
            if not isinstance(allowed, list) or not all(isinstance(name, str) for name in allowed):
                raise ValueError("agent_names must be a list of Context Agent names")
            agents = {name: agents[name] for name in allowed if name in agents}
        return agents

    async def _list_projects(self, agent: ProjectContextAgent, project_name: str | None):
        root = self.app_context.app_config.workspace_path("project_dir")
        allowed = await agent.file_system.map_workspace_paths(self.context.get("_allowed_paths"))
        scope = self.request_grant(agent.file_system, CallScope([root]).restrict(allowed))
        return [
            {"project_name": name, "path": path}
            for name, paths in agent.projects.items()
            if (project_name is None or name == project_name) and scope.allows(root.child(name))
            for path in paths
        ]

    async def execute(self):
        action = self.context.get("action", "list")
        if action != "list_projects" and (self.context.get("_allowed_paths") is not None or ContextRun.current(self)):
            raise PermissionError("Managing an agent requires its full workspace")

        agents = self._agents()
        name = self.context.get("agent_name")
        project = self.context.get("project_name")
        response = self.context.response
        if action == "list" and name is None:
            response.answer = [await _status(agent) for agent in agents.values()]
            return response

        if action == "list_projects" or project is not None:
            agent = agents.get("auto-project")
            if not isinstance(agent, ProjectContextAgent):
                raise ValueError("Project agent is unavailable")
            if action == "list_projects":
                response.answer = await self._list_projects(agent, project)
            else:
                response.answer = await agent.configure_project(**self.context.arguments)
            return response

        agent = agents.get(name)
        if agent is None:
            raise ValueError(f"Unknown Context Agent: {name}")
        if action == "list":
            response.answer = [await _status(agent)]
        elif action in ("enable", "disable"):
            await agent.inbox.control.switch(action == "enable")
            if agent.inbox.control.enabled:
                agent.inbox.wake()
            response.answer = await _status(agent)
        else:
            task = await agent.manage_task(action, task=self.context.get("task"))
            response.answer = {"agent_name": name, **task}
        return response
