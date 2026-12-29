"""Fixture with a plugin-specific recording task."""

from reme_app import register
from reme.plugins.context.components.agent import PluginContextAgent


@register("review")
class ReviewAgent(PluginContextAgent):
    pass
