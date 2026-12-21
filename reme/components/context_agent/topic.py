"""Maintain a named topic under the global notes directory."""

from ...core.registry import R
from ...schema.file_path import RemePath, validate_portable_filename
from .base import ContextAgent


@R.register("topic")
class TopicContextAgent(ContextAgent):
    def __init__(self, *, topic_name: str, **kwargs):
        validate_portable_filename(topic_name)
        super().__init__(**kwargs)
        self.topic_name = topic_name

    def target(self, items):
        root = RemePath.from_relative(self.config.global_dir).child(self.topic_name)
        return root.child("OVERVIEW.md"), {"topic_name": self.topic_name}
