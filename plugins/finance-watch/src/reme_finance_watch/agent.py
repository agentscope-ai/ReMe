"""Prepare one immutable market snapshot for each review of a durable page."""

from datetime import datetime
from functools import partial

from reme.components.context_agent import ContextAgent

from .connector import now
from .market import MarketSampler


class FinanceAgent(ContextAgent):
    require_read = True

    def __init__(self, *, metals=False, **kwargs):
        super().__init__(**kwargs)
        self.metals = str(metals).lower() in {"1", "true"}

    async def prepare_inputs(self, items):
        sampler = MarketSampler(
            now, self.inbox.state, partial(self.inbox.update, self.inbox.state_path), self.logger, self.metals
        )
        quotes = await sampler.sample(pending=bool(items))
        inputs = []
        for item in items:
            if item.get("kind") == "news":
                stamp = datetime.fromisoformat(item["published_at"])
                age = int((sampler.at - stamp).total_seconds()) if stamp.utcoffset() is not None else None
                item = {**item, "age_seconds": age}
            inputs.append(item)
        return [*inputs, *quotes]

    def instructions(self, path, task):
        tools = super().instructions(path, "")
        return f"{tools}\n当前北京时间 {now().isoformat()}。\n\n# 本轮任务（优先遵守）\n{task.strip()}"
