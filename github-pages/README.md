# ReMe documentation site

This package builds the VitePress site published at <https://reme.agentscope.io>. The canonical documentation lives in
`docs/`. Selected guides and repository READMEs are mirrored into a disposable
source tree during the build. Do not edit `.generated/` or `dist/`.

See the [design document](./DESIGN.md) for the product story, page structure and illustration guide.

## Requirements

- Node.js 22.13 or newer
- npm

## Local development

```bash
cd github-pages
npm ci
npm run dev
```

The development server prints its local URL. Restart it after changing a mirrored guide or files under `reme/builtin/config/`
so the generated source tree and Job reference are refreshed. Changes under `docs/` are also refreshed on restart.

### Live prompt preview

Run these commands from `github-pages/`. Open the URL printed by the watcher.
It defaults to [Prompts](http://127.0.0.1:4187/zh/prompts) and tries the next port if needed.
The preview keeps that port across reloads, even if an earlier port becomes available.

| Command | Action |
| --- | --- |
| `npm run watch:prompts` | Start the preview or print the running preview's URL. |
| `npm run restart:prompts` | Stop this checkout's preview and start it in the current terminal. |
| `npm run stop:prompts` | Stop this checkout's preview from another terminal. |

Save a built-in `SKILL.md`, preset, agent, wrapper, Step or Auto Finance YAML file to refresh both languages.
The browser keeps the selected entry and tab. If generation fails, the last valid preview stays open.
Fix the file and save again to retry. Press Ctrl+C to stop.

All top-level sidebar groups start open. Click a heading or focus it and press Enter to toggle it.
Use the shared `group()` helper in `docs/.vitepress/config.mts` for new groups.

The Tool sidebar and Job API share the bilingual categories in `jobGroups` in
`scripts/generate-content.mjs`. Each page lists only its own tools. Unclassified tools appear under
Other. The Files group opens by default. Opening a tool or its parameters expands its category.
You can toggle each category independently.

The watcher uses its own directories under `.generated/` and leaves `dist/` alone.
It uses the same sample inputs and JavaScript formatting as the documentation build.
Changes to Python formatting logic still require a matching update in `scripts/agent-reference.mjs`.

## Validation

```bash
npm test
npm run build
npm run preview
```

The test suite verifies bilingual core pages, canonical-source mappings, generated Job coverage, and disposable output.
The production build is written to `github-pages/dist/` for the GitHub Pages workflow.

## Sources

- `docs/`: canonical guides, VitePress configuration, theme, and brand assets
- `file_system.yaml` and `default.yaml` under `reme/builtin/config/` supply the callable Job reference.
- `CONTRIBUTING.md` and `CONTRIBUTING_ZH.md` supply the English and Chinese contribution guides.
- `plugins/auto-finance/README.md`: Chinese Auto Finance guide. The English guide lives in `docs/en/plugins/auto-finance.md`
- `benchmark/performance/README.md` and `README_ZH.md` supply the English and Chinese Shell benchmarks.
- `docs/{zh,en}/blog/`: localized blog indexes and articles
- `reme/builtin/skills/` supplies each localized Skill body.
- `scripts/agent-reference.mjs` assembles the bilingual Context Agent examples from the wrapper and agent YAML,
  the default preset and the Auto Finance plugin. The catalog combines public tools with private batch tools.
  Static descriptions come from Job configuration. Dynamic descriptions show raw templates from `reme/steps/`,
  preserving flags and variables. The Job reference uses the default service description.
  The Parameters tab renders the localized Job schema, including nested fields and conditional requirements.
  The JSON copy action includes the full parameter schema. Batch-specific limits are applied later by Steps.
  The examples use sample paths and a fixed timestamp. Regenerate the site
  after changing templates or Skills. Keep its formatting in sync with `ContextAgent.instructions` and plugin overrides.
- `scripts/generate-content.mjs`: source mirroring and reference generation

When adding a canonical guide, add both `docs/zh/<name>.md` and `docs/en/<name>.md`, then include it in the appropriate
sidebar in `docs/.vitepress/config.mts`. Add repository-owned guides to `externalDocuments` in the generator rather than
duplicating their full content under `docs/`.

The home page reads its three command and output pairs from the bilingual quick starts. Keep the paired
`bash` and `text` blocks identical in both languages. Run the example against a fresh file service when changing it.
Use canonical paths for links. The build only publishes the current guides and reference pages.

## Deployment

`.github/workflows/deploy-docs.yml` uses the reusable documentation build workflow and publishes `dist/` to GitHub
Pages. `public/CNAME` preserves the `reme.agentscope.io` custom domain.
