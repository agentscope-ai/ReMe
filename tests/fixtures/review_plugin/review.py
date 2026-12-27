"""Fixture with a plugin-specific recording task."""

from reme.app import register
from reme.plugins.context_agent.plugin import PluginContextAgent


@register("review")
class ReviewAgent(PluginContextAgent):
    pass
