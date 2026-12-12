"""Web search providers."""

from .base import BaseSearch, SearchResult, SearchUnavailable
from .dashscope import DashScopeSearch

__all__ = ["BaseSearch", "SearchResult", "SearchUnavailable", "DashScopeSearch"]
