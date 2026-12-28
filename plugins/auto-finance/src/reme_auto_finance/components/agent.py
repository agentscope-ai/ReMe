"""Prepare one immutable market snapshot per invocation."""

from datetime import datetime

from reme.app import register
from reme.plugins.context.components.inbox.batch import encoded_items
from reme.plugins.context.schema.inbox import Delivery
from reme.plugins.context_agent.components.agent.base import ContextAgentSettings
from reme.plugins.context_agent.components.agent.plugin import PluginContextAgent

from ..sources.market import MarketSampler
from ..sources.time import now


class FinanceAgentSettings(ContextAgentSettings):
    metals: bool = False


@register("auto-finance")
class FinanceAgent(PluginContextAgent):
    settings_model = FinanceAgentSettings

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.metals = self.settings.metals

    async def snapshot(self):
        # Poll prices on schedule even when the feeds have no news.
        groups = await super().snapshot()
        groups.setdefault(self.memory_dir(None), [])
        return groups

    async def deliveries(self, refs):
        sampler = MarketSampler(now, self.inbox.state, self.inbox.update_state, self.logger, self.metals)
        quotes = await sampler.sample(pending=bool(refs))
        for ref in refs:
            item = ref["item"]
            if item.get("kind") == "news":
                stamp = datetime.fromisoformat(item["published_at"])
                age = int((sampler.at - stamp).total_seconds()) if stamp.utcoffset() is not None else None
                item = {**item, "age_seconds": age}
            yield Delivery(ref, [item])
        for group in self._quote_groups(quotes):
            yield Delivery(None, group)

    def _quote_groups(self, quotes):
        """Keep a snapshot together when it fits, otherwise group observations by symbol."""

        def fits(items):
            return len(items) <= self.inbox.batch_size and len(encoded_items(items)) <= self.inbox.batch_max_bytes

        if quotes and fits(quotes):
            yield quotes
            return

        by_symbol = {}
        for quote in quotes:
            by_symbol.setdefault(quote["symbol"], []).append(quote)
        for group in by_symbol.values():
            if fits(group):
                yield group
            else:
                for quote in group:
                    yield [quote]
