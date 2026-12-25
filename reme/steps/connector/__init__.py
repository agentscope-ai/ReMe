"""Register connector Steps."""

from .cleanup_resource import CleanupResourceStep
from .collection import CollectConnectorStep

__all__ = ["CleanupResourceStep", "CollectConnectorStep"]
