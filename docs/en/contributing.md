# Contributing

Start with a reproducible example. For CLI or job changes, update the configuration, Skill and examples together. For plugins, test success and retry with synthetic inputs in the plugin directory. Remove credentials, personal paths and private conversations from logs.

Run from the repository root with Python 3.11 or newer and a Rust toolchain.

```bash
python -m pip install ./rust -e ".[dev,core]"
python -m pytest tests -q
pre-commit run --all-files
```

Edit matching guides in `docs/en/` and `docs/zh/`. Check the site with Node.js 22.13 or newer.

```bash
cd github-pages
npm ci
npm test
npm run build
```

Describe the reproduction steps, checks and effects on existing workspaces in your PR. Include a minimal example when [reporting an issue](https://github.com/agentscope-ai/ReMe/issues).
