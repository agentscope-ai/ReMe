"""Atomic workspace controls shared by collectors and their lifecycle manager."""

import asyncio
from datetime import datetime, timezone

from ....schema.proactive_connector import ConnectorControl
from ....schema.proactive_runtime import validate_agent_name
from ....utils.async_utils import complete_in_thread
from ....utils.files.path_lock import get_path_lock
from ....utils.files.workspace_files import WorkspaceFiles


def _read(files, path, name):
    missing = object()
    value = files.read_json(path, missing)
    if value is missing:
        return ConnectorControl(connector_job=name).model_dump(mode="json", exclude_none=True)
    required = {"schema_version", "connector_job", "enabled", "outputs", "updated_at"}
    if (
        not isinstance(value, dict)
        or not required <= value.keys()
        or type(value["schema_version"]) is not int
        or not isinstance(value["updated_at"], str)
    ):
        raise ValueError("Invalid persistent Connector control state")
    control = ConnectorControl.model_validate(value)
    if control.connector_job != name or control.updated_at is None:
        raise ValueError("Invalid persistent Connector control state")
    return control.model_dump(mode="json", exclude_none=True)


class ConnectorControls:
    """Persist Job controls and sparse output overrides in one atomic file."""

    def __init__(self, workspace, metadata_dir):
        self.files = WorkspaceFiles(workspace)
        self.directory = self.files.path(f"{metadata_dir}/proactive/connectors")

    def path(self, name):
        """Validate Job identities before joining paths."""
        return self.files.checked(self.directory / f"{validate_agent_name(name)}.json")

    async def read(self, name):
        """Absent overrides use the configured defaults."""
        return await asyncio.to_thread(_read, self.files, self.path(name), name)

    async def update(self, job_name, **changes):
        """Merge a partial patch under the same path lock used by every writer."""
        if not changes or changes.keys() - {"name", "enabled", "outputs"}:
            raise ValueError("Connector updates accept name, enabled and outputs")
        if any(value is None for value in changes.values()) or changes.get("outputs") == {}:
            raise ValueError("Connector patches cannot be null or empty")
        path = self.path(job_name)
        async with await get_path_lock(path):
            previous = await self.read(job_name)
            current = ConnectorControl.model_validate(
                {
                    **previous,
                    **changes,
                    "outputs": {**previous["outputs"], **changes.get("outputs", {})},
                    "updated_at": datetime.now(timezone.utc),
                },
            ).model_dump(mode="json", exclude_none=True)
            await complete_in_thread(self.files.write_json, path, current)
        return current
