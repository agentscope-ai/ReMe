"""Application hosts registered independently of reusable components."""

from .base import BaseService, create_service
from .http import HttpService
from .mcp import MCPService

__all__ = ["BaseService", "HttpService", "MCPService", "create_service"]
