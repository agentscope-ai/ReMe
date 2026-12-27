"""Framework backends and configuration resources."""

DEFAULT = f"{__package__}.config:default.yaml"
MANAGED = f"{__package__}.config:managed.yaml"

backends = (
    "components.service_client.http",
    "components.service_client.mcp",
    "components.daemon_client.local",
    "steps.system.help",
    "steps.system.version",
    "steps.system.health_check",
    "steps.system.schedule_status",
    "steps.management.manage_plugins",
    "steps.management.manage_components",
    "steps.management.manage_jobs",
    "steps.management.manage_service",
    "steps.management.manage_task",
)
