"""Machine metrics contract and local implementation."""

from .base import MachineComponent
from .local import LocalMachineComponent

__all__ = ["LocalMachineComponent", "MachineComponent"]
