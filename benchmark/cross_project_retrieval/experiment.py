"""Compare fixed queries on fresh Local or SQLite workspaces."""

from dataclasses import dataclass
from tempfile import TemporaryDirectory

from reme import ReMe
from reme.core.schema import RemePath
from reme.core.tools import tool_limits

from .metrics import evidence_rank, summarize

PROJECT = RemePath.parse("remefs://project/alpha")
SIBLING = RemePath.parse("remefs://project/alpha-archive")


@dataclass(frozen=True)
class Topic:
    category: str
    product: str
    setting: str
    value: int
    alternative: int

    @property
    def path(self):
        return str(PROJECT.child(f"{self.category}.md"))


TOPICS = (
    Topic("database", "postgres", "port", 5432, 6432),
    Topic("cache", "redis", "ttl", 300, 900),
    Topic("worker", "celery", "concurrency", 4, 8),
    Topic("gateway", "nginx", "timeout", 30, 60),
)


def notes(condition, copies):
    for topic in TOPICS:
        fact = f"{topic.product} {topic.setting} {topic.value}"
        yield topic.path, fact
        # The category occurs in three files. The setting occurs in one, two or
        # 26, so the broad query never depends on a tie between the two terms.
        for suffix in ("maintenance", "logs", "backups"):
            yield str(PROJECT.child(f"{topic.category}-{suffix}.md")), f"{topic.category} {suffix} enabled"

        if not copies:
            continue
        sibling = {
            "unrelated": "calendar reminders 120",
            "same": fact,
            "conflicting": f"{topic.product} {topic.setting} {topic.alternative}",
        }[condition]
        for i in range(copies):
            yield str(SIBLING.child(str(i)).child(f"{topic.category}.md")), sibling


async def call(app, job, **params):
    result = await app.call(job, **params)
    if not result.success:
        raise RuntimeError(f"{job} failed with {result.answer}")
    return result


async def measure(app, scope, query_type):
    params = {"path": str(PROJECT)} if scope == "path" else {}
    ranks = {}
    other = 0
    for topic in TOPICS:
        noun = topic.product if query_type == "specific" else topic.category
        query = f"{noun} {topic.setting}"
        token = tool_limits.set({"_allowed_paths": [str(PROJECT)]}) if scope == "grant" else None
        try:
            result = await call(app, "search", query=query, limit=5, context_lines=0, **params)
        finally:
            if token is not None:
                tool_limits.reset(token)
        hits = result.metadata["results"]
        ranks[query] = evidence_rank(hits, topic.path, 2)
        other += any(not RemePath.parse(hit["path"]).is_within(PROJECT) for hit in hits)
    return ranks, other / len(ranks)


async def measure_corpus(backend, condition, copies):
    """Start each condition with an independent workspace and a fresh index."""
    components = {
        "storage": {backend: {"backend": backend}},
        "file_system": {"default": {"refs": {"storage": backend}}},
    }
    patch = ["*** Begin Patch"]
    for path, text in notes(condition, copies):
        patch.extend([f"*** Add File: {path}", "+# Settings", f"+{text}"])
    patch.append("*** End Patch")
    results = {}
    with TemporaryDirectory() as root:
        async with ReMe(plugins=["file-system"], workspace={"root": root}, components=components) as app:
            await call(app, "apply_patch", patch="\n".join(patch))
            for scope in ("path", "grant", "workspace"):
                for kind in ("broad", "specific"):
                    results[scope, kind] = await measure(app, scope, kind)
    return results


async def evaluate(backend):
    conditions = [("baseline", 0)]
    conditions.extend((name, n) for n in (1, 25) for name in ("unrelated", "same", "conflicting"))
    baseline = {}
    rows = []
    for condition, copies in conditions:
        observations = await measure_corpus(backend, condition, copies)
        for (scope, kind), (ranks, other) in observations.items():
            if condition == "baseline":
                baseline[scope, kind] = ranks
            rows.append(
                {
                    "condition": condition,
                    "sibling_files": copies * len(TOPICS),
                    "scope": scope,
                    "query_type": kind,
                    "ranks": ranks,
                    "other_project_rate": other,
                    **summarize(ranks, baseline[scope, kind]),
                }
            )
    return {"backend": backend, "results": rows}
