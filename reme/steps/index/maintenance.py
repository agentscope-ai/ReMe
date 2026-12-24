"""Maintain selected indexes in order, sharing source reads within this invocation."""

from ...core.registry import R
from ..base_step import BaseStep


@R.register("maintain_indexes_step")
class MaintainIndexesStep(BaseStep):
    config_keys = frozenset({"targets", "mode"})

    @classmethod
    def prepare_options(cls, context, options):
        if options.get("mode") not in ("refresh", "reconcile"):
            raise ValueError("Expected refresh or reconcile")
        targets = [name.split(".", 1) for name in dict.fromkeys(options["targets"])]
        return dict(mode=options["mode"], targets=targets)

    async def execute(self):
        response = self.context.response
        batches = self.context.data.setdefault("_index_batches", {})
        reconcile = self.kwargs["mode"] == "reconcile"
        for kind, name in self.kwargs["targets"]:
            guard = self.app_context.component_guard(kind, name)
            if not reconcile and guard.locked():
                continue
            try:
                async with guard:
                    index = self.app_context.components[kind][name]
                    operation = index.reconcile if reconcile else index.refresh
                    await operation(batches=batches)
            except Exception as exc:
                self.logger.exception(f"Failed to maintain {kind}.{name}")
                response.success = False
                response.answer = f"{response.answer} {kind}.{name}: {exc}".strip()
        return response
