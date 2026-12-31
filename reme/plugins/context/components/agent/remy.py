"""Receive reminders for the external assistant without running a model."""

from reme_app import register

from ..inbox.reminder import ReminderInbox
from .base import BaseAgent


@register("remy")
class RemyAgent(BaseAgent):
    inbox_class = ReminderInbox
