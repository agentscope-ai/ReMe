"""Check whether two queries about one history rank different versions first."""

import argparse
import asyncio
import json
from itertools import product
from shlex import quote
from tempfile import TemporaryDirectory

from reme import ReMe

TOPICS = (
    ("travel budget", "3000 USD", "2000 USD"),
    ("planning meeting", "Tuesday at 9 AM", "Friday at 2 PM"),
    ("delivery address", "32 Oak Road", "76 Pine Street"),
)
DISTRACTORS = {
    "travel budget": ("work travel", "office budget", "travel safety", "school budget", "weekend travel"),
    "planning meeting": ("work planning", "office meeting", "planning calendar", "lunch meeting", "vacation planning"),
    "delivery address": ("work delivery", "office address", "delivery delay", "email address", "parcel delivery"),
}
MONTHS = ("March", "September")
ROOT = "remefs://project/notes"


def rank(hits, path, line):
    """A nearby line in the displayed passage is not evidence of a match."""
    for position, hit in enumerate(hits, 1):
        if hit["path"] == path and any(line in passage["matched_lines"] for passage in hit["passages"]):
            return position
    return None


def score(pairs):
    """Each pair contains (target rank, alternative rank) for the previous and current queries."""
    queries = [query for previous, current in pairs for query in (previous, current)]
    both = [(target, other) for target, other in queries if target is not None and other is not None]
    return {
        "queries": len(queries),
        "target_at_5": sum(target is not None for target, _ in queries),
        "target_first": sum(target == 1 for target, _ in queries),
        "previous_first": sum(previous[0] == 1 for previous, _ in pairs),
        "current_first": sum(current[0] == 1 for _, current in pairs),
        "both_at_5": len(both),
        "target_before_other": sum(target < other for target, other in both),
        "pairs": len(pairs),
        "pairs_both_first": sum(previous[0] == current[0] == 1 for previous, current in pairs),
    }


async def call(app, job, **params):
    response = await app.call(job, **params)
    if not response.success:
        raise RuntimeError(f"{job} failed: {response.metadata.get('error')}")
    if job == "shell" and response.metadata["reme_shell"]["exit_code"] != 0:
        raise RuntimeError(response.metadata["reme_shell"]["stderr"])
    return response.metadata


async def measure(app, topic, old, new, repeat, swap):
    """Vary term frequency and file ordering independently of the two dates."""
    names = ("b", "a") if swap else ("a", "b")
    paths = [f"{ROOT}/{name}.md" for name in names]
    await call(app, "shell", cmd=f"mkdir -p {ROOT}")
    for i, value in enumerate((old, new)):
        heading = f"{topic.title()}. " if repeat == i else ""
        body = f"Personal note\n{MONTHS[i]} 2026. {heading}My {topic} is {value}."
        await call(app, "shell", cmd=f"echo {quote(body)} > {paths[i]}")
    for i, text in enumerate(DISTRACTORS[topic]):
        await call(app, "shell", cmd=f"echo {quote(text)} > {ROOT}/other{i}.md")
    await call(app, "reconcile_indexes")

    results = {}
    for condition, months in (("without_month", ("", "")), ("with_month", MONTHS)):
        pair = []
        for i, intent in enumerate(("previous", "current")):
            query = f"{intent} {topic} {months[i]}".rstrip()
            response = await call(app, "search", query=query, path=ROOT, context_lines=0, limit=5)
            hits = response["results"]
            pair.append((rank(hits, paths[i], 2), rank(hits, paths[1 - i], 2)))
        results[condition] = pair
    return results


async def run(backend):
    pairs = {"without_month": [], "with_month": []}
    for case, repeat, swap in product(TOPICS, (0, 1), (False, True)):
        with TemporaryDirectory() as root:
            async with ReMe(
                plugins=["file-system"],
                workspace={"root": root},
                components={"storage": {"local": {"backend": backend}}},
            ) as app:
                for condition, pair in (await measure(app, *case, repeat, swap)).items():
                    pairs[condition].append(pair)
    return {name: score(rows) for name, rows in pairs.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("local", "sqlite"), default="local")
    args = parser.parse_args()
    print(json.dumps({"backend": args.backend, "results": asyncio.run(run(args.backend))}, indent=2))
