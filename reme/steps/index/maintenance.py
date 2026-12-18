"""Run one explicitly configured index operation per maintenance Step."""

from ...components.index.context import BaseContextIndex
from ...components.index.graph import BaseFileGraph
from ...components.index.keyword import BaseKeywordIndex
from ...components.index.tag import BaseTagIndex
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..base_step import BaseStep


@R.register("refresh_index_step")
class RefreshIndexStep(BaseStep):
    """Consume queued changes unless this index is already busy."""

    check_sources = False
    context_index = Ref(BaseContextIndex, ComponentEnum.CONTEXT_INDEX)
    keyword_index = Ref(BaseKeywordIndex, ComponentEnum.KEYWORD_INDEX)
    tag_index = Ref(BaseTagIndex, ComponentEnum.TAG_INDEX)
    file_graph = Ref(BaseFileGraph, ComponentEnum.FILE_GRAPH)

    async def execute(self):
        response = self.context.response
        targets = self.kwargs.keys() & {"context_index", "keyword_index", "tag_index", "file_graph"}
        try:
            if len(targets) != 1:
                raise ValueError("Select exactly one keyword_index, tag_index, file_graph or context_index")
            (kind,) = targets
            guard = self.app_context.component_guard(kind, self.kwargs[kind])
            if not self.check_sources and guard.locked():
                return response
            async with guard:
                # Resolve only after any in-flight replacement has published its new generation.
                index = getattr(self, kind)
                batches = self.context.data.setdefault("_index_batches", {})
                if self.check_sources:
                    await index.reconcile(batches=batches)
                else:
                    await index.refresh(batches=batches)
        except Exception as exc:
            # Leave cancellation alone. A failed index must not prevent the next Step from running.
            target = ", ".join(sorted(targets)) or self.backend
            self.logger.exception(f"Failed to maintain {target}")
            response.success = False
            response.answer = f"{response.answer} {target}: {exc}".strip()
        return response


@R.register("reconcile_index_step")
class ReconcileIndexStep(RefreshIndexStep):
    """Compare source versions and publish repairs before advancing to the next index."""

    check_sources = True
