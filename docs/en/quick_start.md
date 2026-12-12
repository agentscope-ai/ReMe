---
title: Quick Start
description: Install and start ReMe, then complete a first file, retrieval, and automatic-memory workflow.
---

# Quick Start

This page gets one working loop running. See [Configuration](./configuration.md) for the full configuration contract and [Services and Deployment](./services.md) for HTTP or MCP integration.

## Installation

ReMe requires Python 3.11+.

Install from pip:

```bash
pip install "reme-ai[core]"
```

Install from source:

```bash
git clone https://github.com/agentscope-ai/ReMe.git
cd ReMe
pip install -e reme_studio/web/python -e ".[core]"
cd reme_studio
npm ci
npm run build:static
cd ..
```

The static build step requires Node.js 22.13 or newer and makes Studio available when running ReMe from the source tree.

Installing the `core` extra is recommended. The current code imports the AgentScope wrapper, and self-evolving memory
also depends on it.

To use agent workflows such as `auto_memory`, `auto_resource`, `auto_dream`, and proactive refresh, configure an LLM:

```bash
cat > .env <<'EOF'
LLM_BACKEND=openai
LLM_MODEL_NAME=qwen3.7-plus
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EOF
```

You can initially omit the LLM configuration if you only need basic file operations and BM25 retrieval.

---

## Start the Service

Start ReMe in one terminal and leave it running:

```bash
reme start
```

The default service address is `127.0.0.1:2333`. If the port is already in use:

```bash
reme start service.port=8181
```

From another terminal, call the running service:

```bash
reme version
reme health_check
reme help
```

`reme help` lists server actions. Ordinary commands invoke server Jobs over HTTP.

For ReMe Studio, install `reme-ai[core]`, start ReMe with `reme start config=proactive`, and open
<http://127.0.0.1:2333/>. The [Studio guide](https://github.com/agentscope-ai/ReMe/blob/main/reme_studio/README.md)
covers setup and development.

---

## Workspace Layout

The default workspace is `.reme/` under the current directory. It is created automatically at startup:

```text
.reme/
├── metadata/   # persistent indexes, graph, catalogs, and related state
├── session/    # source conversation records
├── mem_session/ # generated Agent wrapper sessions/config
├── resource/   # external resources
├── daily/      # daily notes
└── digest/     # long-term memory
```

For directory layers, Markdown frontmatter, and wikilink semantics, see
[Memory as File](./memory_as_file.md).

You can also specify the workspace at startup:

```bash
reme start workspace_dir=/tmp/reme-demo service.port=8181
```

---

## Write, Index, and Search

```bash
reme reme_shell cmd="mkdir -p remefs://digest/wiki"
reme reme_write path=remefs://digest/wiki/quick-start-demo.md content="---
name: Quick Start Demo
---
# Quick Start Demo

The watcher indexes Markdown under daily and digest.

Related [[digest/wiki/search-demo.md]]"
```

The background indexer refreshes changed Markdown sources. Rebuild the BM25 file index from the sources with

```bash
reme reindex scope=bm25
```

Search:

```bash
reme search query="quick start example memory" limit=5
```

Read:

```bash
reme reme_read path=remefs://digest/wiki/quick-start-demo.md start_line=1 end_line=20
```

Each match includes its source URI, original line number and nearby text. See [Memory Search](./memory_search.md).

---

## Files and Daily Notes

```bash
reme reme_shell cmd="stat remefs://digest/wiki/quick-start-demo.md"
reme reme_edit path=remefs://digest/wiki/quick-start-demo.md old="indexes" new="continuously indexes"
reme reme_shell cmd="find remefs://digest -type f -name '*.md'"
```

List the same files over HTTP.

```bash
curl -s http://127.0.0.1:2333/reme_shell \
  -H 'Content-Type: application/json' \
  -d '{"cmd":"find remefs://digest -type f -name \"*.md\""}'
```

Daily notes:

```bash
reme reme_shell cmd="mkdir -p remefs://daily/2026-06-20"
reme reme_write path=remefs://daily/2026-06-20/demo-session.md content="---
name: demo-session
description: Demo session
---
Recorded content"
reme daily_list date=2026-06-20
reme daily_list start_date=2026-06-01 end_date=2026-06-20 page=1 page_size=20
reme daily_reindex date=2026-06-20
```

With the default Local storage, `daily_list` reads these notes from the workspace. Run `daily_reindex` to refresh the daily catalog.

`daily_list` is read-only. Without new parameters, it still lists all notes for `date` (default: today) and returns
`{date, count, notes}`. Both range dates are required, inclusive, and cannot be combined with a non-empty `date`.
Ranges sort by date descending, then path ascending. Ranges or an explicit `page`/`page_size` enable pagination:
page defaults to 1, page size to 100 (maximum 1000), and metadata adds `page`, `page_size`, `total_notes`, `total_pages`.
An empty range has zero pages; a page past the end returns no notes. Totals count readable, valid, authorized notes.
Pagination limits output, not scanning; each request reflects the current files rather than a cross-page snapshot.

---

## Automatic Memory

```bash
reme auto_memory \
  session_id=chat-demo \
  messages='[{"role":"user","content":"I prefer to preserve project experience as Markdown."},{"role":"assistant","content":"Recorded."}]' \
  memory_hint="Record the user's preference"
```

After placing external material under `resource/YYYY-MM-DD/` or directly under `resource/`, the default background task
watches text resources (`md/txt/json/jsonl/csv/yaml/html`) and image resources
(`png/jpg/jpeg/webp/gif/bmp/tiff/heic`). You can also trigger processing manually:

```bash
reme auto_resource changes='[{"path":"resource/2026-06-20/report.md","change":"added"}]'
```

Distill daily notes into long-term digest memory:

```bash
reme auto_dream date=2026-06-20
reme proactive_read date=2026-06-20
```

These flows require a working LLM. Without an LLM configuration, start with basic capabilities such as `write`, `read`,
and
`search`.

For more detail, see [Auto Memory](./auto_memory.md), [Auto Resource](./auto_resource.md),
[Auto Dream](./auto_dream.md), and [Proactive](./proactive.md).

---

## HTTP and Configuration

Every service-enabled Job is exposed as `POST /<job>`:

```bash
curl -s http://127.0.0.1:2333/version \
  -H 'Content-Type: application/json' \
  -d '{}'

curl -s http://127.0.0.1:2333/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"quick start","limit":5}'
```

The default configuration comes from `reme/config/default.yaml`. Override it at startup with dot notation:

```bash
reme start \
  workspace_dir=/tmp/reme-demo \
  service.host=127.0.0.1 \
  service.port=8181 \
  enable_logo=false
```

You can also specify a YAML or JSON configuration file:

```bash
reme start config=/path/to/custom.yaml
```

Continue with the [CLI Reference](./reference/cli.md), [Job API Reference](./reference/jobs.md), or [Diagnostics, Backup, and Recovery](./operations.md).
