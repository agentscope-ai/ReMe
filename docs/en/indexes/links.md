# Link graph index

Before changing Tuesday’s conclusion, find the notes citing it. Use `traverse` to follow a link to its evidence or start from that evidence and find the notes that may need a revision.

## Query the same link from both ends

Create `links.md` and `review.md` in the [quick-start workspace](../quick_start.md#notes). Check that neither file already exists to avoid replacing it. A wiki link in `review.md` points to the Evidence section of `links.md`. A Markdown link in `links.md` points to `tue.md`.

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

After the [index refresh](../memory_search.md#refresh), query from the citing file and then from the cited file.

```bash
reme traverse path=remefs://project/mailer/links.md direction=forward depth=1
reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1
```

The queries have different starting points. Both results include the same edge, with the arrow pointing from the file containing the link to its target.

```text
remefs://project/mailer/links.md -> remefs://project/mailer/tue.md (depth=1)
```

## Choose a direction and depth {#traverse}

Start in the middle at `links.md`. With just `path`, the defaults `direction=both` and `depth=1` show both the note it cites (`tue.md`) and the note citing it (`review.md`).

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

The arrows in `Edges` preserve the original link direction. The edge’s `depth` records when the traversal first encountered it. The original `#Evidence` fragment appears as `anchor=Evidence`. When using the target as a new starting point, pass only the file URI.

```text
remefs://project/mailer/links.md -> remefs://project/mailer/tue.md (depth=1)
remefs://project/mailer/review.md -> remefs://project/mailer/links.md (depth=2, anchor=Evidence)
```

## Start from multiple notes {#multiple}

Put both endpoints in a single `path` array to see the direct neighbors of each.

```bash
reme traverse 'path=["remefs://project/mailer/review.md","remefs://project/mailer/tue.md"]' direction=both depth=1 cli_json=true
```

Both starting notes have depth 0. The traversal reaches `links.md` from both ends and lists it once at depth 1. The combined result includes notes reachable from just one start as well. To identify shared references, inspect each edge’s `source` and `target`.

In the CLI, `cli_json=true` shows the full response. `metadata.graph` includes the deduplicated `seeds`, `nodes` and `edges`. Links between the same files can have separate edges for different anchors. To verify a claim, read the returned file path. Node names and descriptions come from the YAML header. The text summary shows up to 200 characters of each description.

## How Python maintains backlinks

The [link graph](https://github.com/agentscope-ai/ReMe/blob/main/reme/components/index/graph/local.py) parses Markdown and wiki links. It records each outgoing link and keeps a reverse mapping from target to sources. A backlink query on `tue.md` can read the sources directly. If only the header changes, the body hash stays the same and the graph can reuse the links.

For a short wiki link like `[[tue]]`, a file in the same directory takes priority. If there is no local match and several readable files share that name, the target is ambiguous. Use an explicit relative path in that case. A filename or line number in plain text creates no edge.

## When a link is missing

- **Only the starting node appears.** Check `depth`, `direction` and the source. Images, external URLs and links inside code blocks do not create edges between notes. If you only have keywords, find a file path with [`search`](../memory_search.md).
- **A node has `indexed=false`.** The graph has no indexed record for that path. The file may still exist. Read it directly or wait for the [index refresh](../memory_search.md#refresh) after an edit.
- **A start is outside the scope.** The [traversal step](https://github.com/agentscope-ai/ReMe/blob/main/reme/steps/index/traverse.py) rejects the entire request if any start falls outside the readable index scope. Only neighbors within that scope appear in results.
- **The result is too large.** A traversal keeps up to 1,000 nodes and 4,000 edges. If `metadata.graph.truncated` is true, use fewer starts or a smaller depth, then continue from a relevant node.
