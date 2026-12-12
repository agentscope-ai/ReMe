# WebRouter MCP example

This opt-in example uses ReMe's `MCPClient` with a local stdio server. It discovers WebRouter's `search` and `extract`
tools, searches a topic, and extracts a URL you select. It prints the returned text; it does not call ReMe memory jobs,
save files, or ingest web content. WebRouter's keyless search and extract backends can read HTML pages and PDFs.

## Install and run

Install ReMe and `uv` (which provides `uvx`), then run this from the repository root:

```bash
python -m pip install -e .
python integrations/webrouter/example.py "agent memory benchmarks" https://arxiv.org/pdf/2310.08560
```

Python 3.11 or later is required. The example launches the pinned `webrouter[mcp]==0.17.0` package in an isolated `uvx`
environment. The stdio transport does not forward arbitrary variables from the caller's shell, and the WebRouter
process is configured to ignore a `.env` in its working directory and any remembered `.env` path. For intentional
keyed-provider use, WebRouter still reads its own user configuration `.env` (for example, `~/.config/web-router/.env`
on Linux); credentials from that file remain local to the WebRouter process. The MCP server is restricted to `search`
and `extract`, and `load_env` is disabled.

The topic and URL are sent to the providers selected by WebRouter. Keyless backends are free to start; providers that
need credentials may incur charges if you configure them in WebRouter's user configuration directory. Review URLs
before submitting them.

## Tests

The unit tests use a local stdio MCP server and do not contact WebRouter or public web providers:

```bash
python -m pytest tests/unit/test_webrouter_example.py -q
```

For server behavior and configuration, see [WebRouter's MCP documentation](https://docs.webrouter.net/mcp-server).
