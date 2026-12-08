"""Workspace location history backends."""

from .base import BaseLocationHistory
from .local import LocalLocationHistory

__all__ = ["BaseLocationHistory", "LocalLocationHistory"]
