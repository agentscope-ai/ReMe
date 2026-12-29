# Link graph index

If Tuesday’s test result is wrong, which conclusions need a correction? Use `traverse` to find the notes that cite it.

![The link runs from links.md to tue.md. Forward traversal starts at the citing file and backward traversal starts at the target.](../../figure/reme5/links.svg)

## How Python maintains backlinks

The [graph](../../../reme/plugins/file_system/components/index/graph/local.py) tracks sources and targets of Markdown and wiki links in the [body](../../../reme/plugins/file_system/documents/markdown.py). Both arrows below point from a citing note to its target. `#Evidence` is an anchor on the first edge.

```text
review.md ──[[links#Evidence]]──▶ links.md ──[See Tuesday](tue.md)──▶ tue.md
```

The [resolver](../../../reme/plugins/file_system/documents/resolver.py) starts in the source directory. `[[tue]]` prefers a file there. Use an explicit relative path when several candidates elsewhere share a name.

When `links.md` switches to `mon.md`, the next refresh moves that backlink from `tue.md` to `mon.md`. Header-only edits reuse existing links.

## Query the same link from both ends

Create both notes in the [demo directory](../quick_start.md#notes). `Add File` rejects an existing destination. If the second creation fails, check `changed_paths` and add only the missing file.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/links.md
+# Evidence
+[See Tuesday](tue.md)
*** Add File: remefs://project/mailer/review.md
+[[links#Evidence]]
*** End Patch
PATCH
```

After the [refresh](../memory_search.md#refresh), query both ends.

```bash
reme traverse path=remefs://project/mailer/links.md direction=forward depth=1
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

Both results contain the same edge. Its arrow keeps the original direction even during a backward traversal.

```text
remefs://project/mailer/links.md -> remefs://project/mailer/tue.md (depth=1)
```

## Choose a direction and depth {#traverse}

Defaults are `direction=both` and `depth=1`. The table shows only the new chain. After the [quick start](../quick_start.md#summary) or [search exercise](../memory_search.md#links), incoming links to `tue.md` may also include `SUMMARY.md` and `decision.md`.

| Goal | Start at | Parameters | Additional notes |
| --- | --- | --- | --- |
| Inspect the starting node only | `links.md` | `depth=0` | None |
| Find the note it cites | `links.md` | `direction=forward` | `tue.md` |
| Find direct citations of Tuesday’s conclusion | `tue.md` | `direction=backward` | `links.md` |
| Include indirect citations | `tue.md` | `direction=backward depth=2` | `links.md` and `review.md` |

To see which notes a change to Tuesday’s conclusion might affect, follow incoming links for two hops.

```bash
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=2
```

The number beside each entry in `Nodes` gives the fewest links needed to reach that note from the start. Here, the direct citation is one hop away and the indirect citation is two hops away.

```text
[0] remefs://project/mailer/tue.md
[1] remefs://project/mailer/links.md
[2] remefs://project/mailer/review.md
```

Check the depth by changing `depth` from 2 to 1. The indirect citation `review.md` drops out. The [sample summary](../quick_start.md#summary) cites `tue.md` directly, so `SUMMARY.md` stays at depth 1 in both results if you kept it.

The arrows in `Edges` preserve the original link direction. The edge’s `depth` records when the traversal first encountered it. The original `#Evidence` fragment appears as `anchor=Evidence`. When using the target as a new starting point, pass only the file URI.

```text
remefs://project/mailer/links.md -> remefs://project/mailer/tue.md (depth=1)
remefs://project/mailer/review.md -> remefs://project/mailer/links.md (depth=2, anchor=Evidence)
```

Breadth-first traversal processes nearby notes first. Nodes are deduplicated by path and edges by source, target and anchor. Two notes that cite each other cannot cause an endless loop.

## Start from multiple notes {#multiple}

Pass multiple starting paths as an array in `path`. If a ReMe agent sends the array as a JSON string, the tool decodes it once and checks each path and its permissions. Direct API calls still require an array for multiple paths.

```bash
reme traverse 'path=["remefs://project/mailer/review.md","remefs://project/mailer/tue.md"]' direction=both depth=1 --json
```

Both seeds have depth 0. `links.md` appears once at depth 1. Results include notes reachable from either seed. For shared references, compare `source` and `target` in `metadata.graph.edges`. `seeds` lists starting notes and `nodes` lists all nodes.

## When a link is missing

- **Only the starting node appears.** Check `depth`, `direction` and the source. Images, external URLs and links inside code blocks do not create edges between notes. If you only have keywords, find a file path with [`search`](../memory_search.md).
- **A node has `indexed=false`.** The graph has no indexed record for that path. The file may still exist. Read it directly or wait for the [index refresh](../memory_search.md#refresh) after an edit.
- **A start is outside the scope.** The [traversal step](../../../reme/plugins/file_system/steps/traverse.py) rejects the entire request if any start falls outside the readable index scope. Only neighbors within that scope appear in results.
- **The result is too large.** A traversal keeps up to 1,000 nodes and 4,000 edges. If `metadata.graph.truncated` is true, use fewer starts or a smaller depth, then continue from a relevant node.
