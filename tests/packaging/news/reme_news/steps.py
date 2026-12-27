from collections import Counter

from reme.app import BaseComponent, BaseStep, Ref, Request, register


class Report(Request):
    sources: list[str]


@register("sources")
class SourceCounter(BaseComponent):
    component_type = "counter"

    def count(self, sources):
        return dict(Counter(sources))


@register("count_news")
class CountNews(BaseStep):
    input_model = Report
    counter = Ref(SourceCounter)

    async def execute(self, ctx):
        return self.counter.count(ctx.request.sources)
