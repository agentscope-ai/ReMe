---
title: Frequently Asked Questions
description: Quick answers for ReMe installation, services, models, retrieval, files, and plugins.
---

# Frequently Asked Questions

## Do basic file operations require a model API key?

No. `write`, `read`, `list`, `stat`, BM25 search, wikilink traversal, and `proactive_read` work without model
credentials. `auto_memory`, `auto_resource`, `auto_dream`, and proactive refresh require an LLM.

## Does keyword search require an embedding key?

The `search` Job ranks Markdown files using BM25 and matching term positions. Embedding credentials apply to operations that use an embedding store. See [Memory Search](./memory_search.md).

## Why did `reme reindex` not discover a new file?

Run `reme reindex scope=bm25` to scan the configured source directories on the bound FileSystem. Check that the file has a `.md` extension, is under a configured `source_dirs` entry and contains searchable body text.

## How do I use another workspace?

```bash
reme start workspace_dir=/absolute/path/to/memory
```

Ordinary CLI calls discover the running service, so they do not need the workspace argument again.

## What if port 2333 is occupied?

Do not stop an unknown listener. Select another port:

```bash
reme start service.port=8181
```

Then confirm it with `reme find_reme`.

## Why is an installed plugin missing its Jobs?

Installation only makes the distribution discoverable in the active Python environment. Enable it for the Application:

```bash
reme start plugins='["auto-fin"]'
```

Restart a running service after changing package or enablement state.

## May I edit workspace Markdown directly?

Yes. Files are the source of truth and the default schedule checks for external edits at startup and daily at 03:00 in the application time zone. Keep frontmatter valid, use complete workspace-relative wikilinks, and avoid unconditional concurrent saves.

## May I expose ReMe publicly?

Remote HTTP deployments can use HTTPS and `REME_API_TOKEN` or an authenticated platform ingress. Jobs can modify workspace files. Restrict exposed operations with `service.jobs`.

## How should I back up and migrate memory?

Stop writes and back up the complete workspace. `session/`, `resource/`, `daily/`, and `digest/` are the key sources; `metadata/` can be backed up or rebuilt. See [Diagnostics, Backup, and Recovery](./operations.md).

## Why is Studio unavailable?

The base `reme-ai` package has no frontend assets. Install `reme-ai[core,studio]`, or set `service.web_static_dir`. Missing Studio assets do not disable the Job API.

## Which capabilities does the running service expose?

```bash
reme help
reme app_config
```

Static documentation describes defaults; plugins and custom configuration may change the active service.
