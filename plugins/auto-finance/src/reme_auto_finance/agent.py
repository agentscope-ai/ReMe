"""Prepare one immutable market snapshot for each review of a durable page."""

from datetime import datetime

from reme.components.context_agent import TopicContextAgent

from .connector import now
from .market import MarketSampler


class FinanceAgent(TopicContextAgent):
    def __init__(self, *, metals=False, **kwargs):
        super().__init__(**kwargs)
        self.metals = str(metals).lower() in {"1", "true"}

    async def prepare_inputs(self, items):
        sampler = MarketSampler(now, self.inbox.state, self.inbox.update_state, self.logger, self.metals)
        quotes = await sampler.sample(pending=bool(items))
        inputs = []
        for item in items:
            if item.get("kind") == "news":
                stamp = datetime.fromisoformat(item["published_at"])
                age = int((sampler.at - stamp).total_seconds()) if stamp.utcoffset() is not None else None
                item = {**item, "age_seconds": age}
            inputs.append(item)
        return [*inputs, *quotes]

    def current_time(self) -> datetime:
        return now()
