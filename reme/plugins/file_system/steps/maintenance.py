"""Share source reads across the selected indexes within one invocation."""

from typing import Literal

from reme.app import BaseStep, FlowError, Settings, register


class IndexSettings(Settings):
    mode: Literal["refresh", "reconcile"]
    targets: list[str]


@register("maintain_indexes_step")
class MaintainIndexesStep(BaseStep):
    settings_model = IndexSettings

    async def execute(self, ctx):
        batches = ctx.values.setdefault("_index_batches", {})
        failed = []
        for target in dict.fromkeys(self.settings.targets):
            kind, name = target.split(".", 1)
            guard = ctx.app.component_guard(kind, name)
            if self.settings.mode == "refresh" and guard.locked():
                continue
            async with guard:
                index = await ctx.app.graph.get(kind, name)
                operation = index.reconcile if self.settings.mode == "reconcile" else index.refresh
                try:
                    await operation(batches=batches)
                except Exception:
                    ctx.logger.exception("Failed to maintain %s", target)
                    failed.append(target)
        if failed:
            raise FlowError("index_error", "Failed indexes: " + ", ".join(failed))
