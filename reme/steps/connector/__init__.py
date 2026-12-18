"""Register connector Steps."""

from .cleanup_resource import CleanupResourceStep
from .collection import CollectConnectorStep
from .harness_watch import HarnessWatchStep

__all__ = ["CleanupResourceStep", "CollectConnectorStep", "HarnessWatchStep"]
