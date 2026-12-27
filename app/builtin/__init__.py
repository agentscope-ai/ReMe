"""Select the exact modules that declare built-in backends."""

from importlib import import_module


def modules():
    return tuple(
        import_module(f"{(__package__ or '').rpartition('.')[0]}.{path}")
        for path in (
            "components.client.http",
            "components.client.mcp",
            "components.daemon_client",
            "components.machine.local",
            "steps.system.help",
            "steps.system.version",
            "steps.system.health_check",
            "steps.system.schedule_status",
            "steps.management.machine_status",
            "steps.management.manage_plugins",
            "steps.management.manage_components",
            "steps.management.manage_jobs",
            "steps.management.manage_service",
            "steps.management.manage_task",
        )
    )
