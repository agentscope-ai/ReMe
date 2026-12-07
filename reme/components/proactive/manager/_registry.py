"""Agent-owned configuration files; directory scans are the registry."""

from datetime import datetime
import re

from .base import TaskNotFoundError
from ....constants import CHAT_AGENT_NAME
from ....utils.cron_utils import next_cron_time
from ....utils.files.workspace_files import WorkspaceFiles
from ....schema.proactive_runtime import validate_agent_name
from ....schema.proactive_agent import (
    CreateProactiveRuntimeConfig,
    ProactiveRuntimeDefinition,
    ProactiveRuntimeConfig,
    ProactiveRuntimeSettings,
)


class RuntimeRegistry:
    """Keep one editable config per agent and no duplicate global index."""

    def __init__(self, files: WorkspaceFiles, directory: str, logger):
        self.files = files
        self.logger = logger
        self._last_issues: dict[str, str] = {}
        self.directory = files.path(directory)
        if self.directory == files.workspace:
            raise ValueError("reme_agent_dir must be a workspace subdirectory")

    def directory_for(self, agent: ProactiveRuntimeDefinition):
        """Every task owns one stable directory directly under the Agent root."""
        return self.files.checked(self.directory / agent.agent_name)

    def path(self, agent_name: str):
        """Resolve chat or a retained task identity, including deleted tasks."""
        validate_agent_name(agent_name)
        if agent_name == CHAT_AGENT_NAME:
            raise ValueError("Remy is not managed by AgentManager")
        return self.directory_for(self.get(agent_name, include_deleted=True))

    def _paths(self):
        return [path for path in sorted(self.directory.glob("*/config.json")) if path.parent.name != CHAT_AGENT_NAME]

    def configured_names(self) -> set[str]:
        """Reserve every persisted name, including unavailable or deleted definitions."""
        return {path.parent.name.casefold() for path in self._paths()}

    def load(self, *, include_deleted=False) -> tuple[dict[str, ProactiveRuntimeDefinition], dict[str, str]]:
        """Load valid definitions and report damaged files individually."""
        agents, issues = {}, {}
        for path in self._paths():
            try:
                agent = ProactiveRuntimeDefinition.model_validate_json(self.files.read(path))
                if path.parent != self.directory_for(agent):
                    raise ValueError(f"agent config does not match its directory: {path}")
                agents[agent.agent_name] = agent
            except (OSError, ValueError) as exc:
                issues[path.parent.name] = str(exc)

        issues.update(self._name_issues(agents))
        for name, error in issues.items():
            if self._last_issues.get(name) != error:
                self.logger.error(f"Proactive Runtime {name} has an invalid definition: {error}")
        self._last_issues = issues.copy()
        return {
            name: agent
            for name, agent in agents.items()
            if name not in issues and (include_deleted or agent.deleted_at is None)
        }, issues

    def get(self, agent_name, *, include_deleted=False):
        """Resolve an identity and report its configuration error directly."""
        agents, issues = self.load(include_deleted=include_deleted)
        if agent_name in issues:
            raise ValueError(f"Invalid Proactive Runtime {agent_name}: {issues[agent_name]}")
        if agent_name not in agents:
            raise TaskNotFoundError(f"proactive agent not found: {agent_name}")
        return agents[agent_name]

    @staticmethod
    def _name_issues(agents):
        names, projects, issues = {}, {}, {}
        for name, agent in agents.items():
            previous = names.setdefault(name.casefold(), name)
            if previous != name:
                issues[previous] = issues[name] = "proactive agent names must be unique, including case"
            if agent.project_name and agent.deleted_at is None:
                previous = projects.setdefault(agent.project_name.casefold(), name)
                if previous != name:
                    issues[previous] = issues[name] = "Each project can have only one active Runtime"
        for key, name in names.items():
            for pattern in (r"(.+)_\d{6}", r"(.+)_\d{6}_\d+"):
                match = re.fullmatch(pattern, key)
                if match and match[1] in names:
                    message = f"agent name conflicts with timestamped records: {name}"
                    issues[name] = issues[names[match[1]]] = message
        return issues

    def save(self, agent):
        """Publish one validated definition without rewriting other agents."""
        self.files.write_json(self.directory_for(agent) / "config.json", agent.model_dump(mode="json"))

    @staticmethod
    def _validate_schedule(config: ProactiveRuntimeConfig, now: datetime) -> None:
        """Reject schedules without a next occurrence before publishing configuration."""
        if config.agent_type == "time":
            next_cron_time(config.schedule, now)

    def prepare_create(self, config, now: datetime, defaults):
        """Validate creation or restoration before publishing any task state."""
        supplied = dict(config)
        name = validate_agent_name(supplied.get("agent_name"))
        agents, _ = self.load(include_deleted=True)
        previous = next((v for k, v in agents.items() if k.casefold() == name.casefold()), None)
        if previous is None:
            if name.casefold() in self.configured_names():
                raise ValueError("An unavailable definition already owns this name")
            values = {**defaults, **supplied}
            if supplied.get("agent_type") == "interval" and "interval_minutes" not in supplied:
                raise ValueError("Interval tasks require interval_minutes (null for one run)")
        else:
            if previous.agent_name != name or previous.deleted_at is None:
                raise ValueError("Task already exists")
            if supplied.get("agent_type") != previous.agent_type:
                raise ValueError("Task trigger type cannot change after creation")
            if any(supplied[key] != value for key, value in previous.wiring().items() if key in supplied):
                raise ValueError("Proactive Runtime wiring cannot change on restore")
            values = {
                **previous.model_dump(exclude={"created_at", "deleted_at", "interval_override"}),
                **supplied,
                "enabled": supplied.get("enabled", True),
            }
        config = CreateProactiveRuntimeConfig.model_validate(values)
        self._validate_schedule(config, now)
        agent = ProactiveRuntimeDefinition(
            **config.model_dump(exclude={"task_description"}),
            created_at=previous.created_at if previous else now,
            interval_override=previous.interval_override if previous else None,
        )
        agents[agent.agent_name] = agent
        if issues := self._name_issues(agents):
            raise ValueError(next(iter(issues.values())))
        return agent, previous is not None

    def update(self, agent_name, patch, now: datetime, *, interval_override=None):
        """Only operational settings can be changed after creation."""
        if not (patch or interval_override) or set(patch) - ProactiveRuntimeSettings.model_fields.keys():
            raise ValueError("Update requires supported runtime settings")
        agent = self.get(agent_name)
        if agent.agent_type != "interval" and ("interval_minutes" in patch or interval_override is not None):
            raise ValueError("Only interval tasks accept interval settings")
        candidate = ProactiveRuntimeDefinition.model_validate(
            {**agent.model_dump(), **patch, "interval_override": interval_override or agent.interval_override},
        )
        if candidate.schedule != agent.schedule or candidate.enabled and not agent.enabled:
            self._validate_schedule(candidate, now)
        self.save(candidate)
        return candidate

    def delete(self, agent_name, now):
        """Retain configuration and workspace history as a restorable tombstone."""
        agent = self.get(agent_name)
        agent = agent.model_copy(update={"deleted_at": now})
        self.save(agent)
        return agent
