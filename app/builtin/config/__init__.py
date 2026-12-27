"""Framework defaults and the extra bindings for daemon-managed services."""

DEFAULT = f"{__name__}:default.yaml"
MANAGED = f"{__name__}:managed.yaml"

__all__ = ["DEFAULT", "MANAGED"]
