"""Scheduled retention for temporary resources beneath the application resource root."""

import asyncio
from contextlib import AsyncExitStack
from datetime import datetime

from ..base_step import BaseStep
from ._path import check_path_permission
from ...core.registry import R
from ...schema import ApplicationConfig
from ...schema.resource_cleanup import ResourceCleanupPolicy
from ...utils.async_utils import complete_in_thread
from ...utils.files.path_lock import get_path_lock
from ...utils.files.resource_cleanup import ResourceCleanup, resource_sources
from ...utils.files.workspace_files import WorkspaceFiles
from ...utils.proactive_overview import notify_overview
from ...utils.timezone_utils import resolve_timezone


@R.register("cleanup_resource_step")
class CleanupResourceStep(BaseStep):
    """Apply one validated policy, preserving collection checkpoints and pending observations."""

    async def execute(self):
        assert self.context is not None
        config = self.app_context.app_config if self.app_context else ApplicationConfig()
        policy = ResourceCleanupPolicy(
            ttl_days=self.context.get("ttl_days", self.kwargs.get("ttl_days", 3)),
            overrides=self.context.get("overrides", self.kwargs.get("overrides", {})),
        )
        files = WorkspaceFiles(self.workspace_path)
        root = files.path(config.resource_dir)
        if root == files.workspace:
            raise ValueError("resource_dir must be a workspace subdirectory")
        if not check_path_permission(files.workspace, root, self.context.get("_allowed_paths")):
            raise PermissionError("no permission to clean resource_dir")
        sources = await asyncio.to_thread(resource_sources, root)
        async with AsyncExitStack() as stack:
            # Producers keep their per-source locks. The root lock serializes new Inbox admissions.
            for source in sources:
                await stack.enter_async_context(await get_path_lock(source))
            await stack.enter_async_context(await get_path_lock(root))
            cleanup = ResourceCleanup(
                files,
                root,
                files.path(config.reme_agent_dir),
                datetime.now(resolve_timezone(config.timezone)).date(),
                policy,
                sources=sources,
            )
            result = await complete_in_thread(cleanup.run)
        self.context.response.metadata.update(result)
        self.context.response.success = not result["errors"]
        self.context.response.answer = (
            f"Deleted {len(result['deleted_paths'])} expired resource paths; "
            f"deferred {len(result['skipped_paths'])}; failed {len(result['errors'])}"
        )
        notify_overview(self)
        return self.context.response
