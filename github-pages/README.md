# ReMe documentation site

This package builds the VitePress site published at <https://reme.agentscope.io>. The canonical documentation lives in
`docs/`. Selected guides and repository READMEs are mirrored into a disposable
source tree during the build. Do not edit `.generated/` or `dist/`.

See the [design document](./DESIGN.md) for the product story, page structure and illustration guide.
The [ReMe 5 review checklist](./DOCS_REVIEW.md) links each bilingual page to its source and records how it was checked.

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

### Interface translations

Edit [zh.json](../docs/.vitepress/i18n/zh.json) and [en.json](../docs/.vitepress/i18n/en.json)
together. VitePress, Vue components and the Node generators share the same
[language registry](../docs/.vitepress/i18n/index.mjs). The build checks that all keys have
nonempty translations and that named placeholders match. Each language can reorder placeholders.

Use `const { text, url } = useI18n()` in a theme component, then read `text.common.copied`
in the template or `text.value.common.copied` in a computed property. Use `url("quick_start")`
for links within the current language. Generators read `messages[language]` directly.
Keep guide prose in `docs/zh/` and `docs/en/`. Job descriptions, prompts and Skills still
come from the ReMe configuration and packaged resources.

### Live prompt preview

Run these commands from `github-pages/`. Open the URL printed by the watcher.
It defaults to [Prompts](http://127.0.0.1:4187/zh/prompts) and tries the next port if needed.
The preview keeps that port across reloads, even if an earlier port becomes available.

| Command | Action |
| --- | --- |
| `npm run watch:prompts` | Start the preview or print the running preview's URL. |
| `npm run restart:prompts` | Stop this checkout's preview and start it in the current terminal. |
| `npm run stop:prompts` | Stop this checkout's preview from another terminal. |

Save a quick start example (`quick_start.md` or `installation.md`), translation JSON file, built-in `SKILL.md`, preset, agent, wrapper, Step or Auto Finance YAML file to refresh both languages.
The browser keeps the selected entry and tab. If generation fails, the last valid preview stays open.
Fix the file and save again to retry. Press Ctrl+C to stop.

All top-level sidebar groups start open. Click a heading or focus it and press Enter to toggle it.
Define regular tab groups in `docs/.vitepress/routes.mjs` and their labels in both locale dictionaries.

The Tool sidebar and Job API share the bilingual categories in `jobGroups` in
`scripts/generate-content.mjs`. Each page lists only its own tools. Unclassified tools appear under
Other. The Files group opens by default. Opening a tool or its parameters expands its category.
You can toggle each category independently.

The watcher uses its own directories under `.generated/` and leaves `dist/` alone.
It uses the same sample inputs and JavaScript formatting as the documentation build.
Changes to Python formatting logic still require a matching update in `scripts/agent-reference.mjs`.

## Technical illustrations

Edit the shared drawing primitives or individual diagrams in [figures.mjs](./scripts/figures.mjs).
Run `npm run figures` in this directory and include the resulting standalone SVGs under
[`docs/figure/`](../docs/figure/) with the change. The site build reads those same files as GitHub.
Check both themes and reduced motion. Provide localized alt text and explain the result in the guide.
The ReMe wordmark and the interactive homepage illustration are maintained separately.

## Validation

```bash
npm test
npm run build
npm run preview
```

The test suite verifies bilingual core pages, canonical-source mappings, generated Job coverage, and disposable output.
The build checks page routes, anchors, source links and the text exports listed in `llms.txt`.
The production build is written to `github-pages/dist/` for the GitHub Pages workflow.

## Sources

- `docs/`: canonical guides, VitePress configuration, theme, and brand assets
- `file_system.yaml` and `default.yaml` under `reme/builtin/config/` supply the callable Job reference.
- `CONTRIBUTING.md` and `CONTRIBUTING_ZH.md` supply the English and Chinese contribution guides.
- `plugins/auto-finance/README.md`: Chinese Auto Finance guide. The English guide lives in `docs/en/plugins/auto-finance.md`
- `benchmark/performance/README.md` and `README_ZH.md` supply the English and Chinese Shell benchmarks.
- `docs/{zh,en}/blog/`: localized blog indexes and articles
- `reme/builtin/skills/` supplies each localized `SKILL.md`. The preview shows the YAML fields and
  rendered Markdown. Agent system prompts list each configured Skill's name, description and read-only ReMe path.
- `scripts/agent-reference.mjs` assembles the bilingual Context Agent examples from the wrapper and agent YAML,
  the default preset and the Auto Finance plugin. The catalog combines public tools with private batch tools.
  Static descriptions come from Job configuration. Each distinct leading flag in a Step template
  gets a tab in source order. The generator keeps shared lines and the selected flag's lines, strips
  the flag and renders the complete Markdown. The Template tab preserves all flags.
  Preview, Source and Copy use the same panel. Contents lists only headings in that preview.
  The Job reference uses the version exposed by the default service.
  The Parameters tab renders the localized Job schema, including nested fields and conditional requirements.
  The JSON copy action includes the full parameter schema. Batch-specific limits are applied later by Steps.
  The examples use sample paths and a fixed timestamp. Regenerate the site
  after changing templates or Skills. Keep placeholder substitution in sync with `PromptHandler.render_template`.
- `scripts/generate-content.mjs`: source mirroring and reference generation

When adding a canonical guide, add both `docs/zh/<name>.md` and `docs/en/<name>.md`, then include it in the appropriate
group in `docs/.vitepress/routes.mjs`. For example, `docs/zh/memory_search.md` is served at
`/zh/guide/memory_search`. Link to real files in the repository. For example, from `docs/zh/developers.md`
use `../../CONTRIBUTING_ZH.md`. Register mirrored guides in `externalDocuments` so the site can route these links
to the corresponding tab. Use the canonical site URL for generated pages with no source guide, such as
`https://reme.agentscope.io/zh/prompts/skills`. Previous addresses redirect to the current tab.
Copy Markdown, per-page `llms.txt` and `llms-full.txt` share the same absolute URLs. Links inside code
examples stay literal.

The home page reads the Local start command from `installation.md`, then the note setup and three command and output pairs from `quick_start.md`. Keep the paired
`bash` and `text` blocks identical in both languages. Run the example against a fresh file service when changing it.
Use canonical paths for links. The build only publishes the current guides and reference pages.

## Deployment

`.github/workflows/deploy-docs.yml` uses the reusable documentation build workflow and publishes `dist/` to GitHub
Pages. `public/CNAME` preserves the `reme.agentscope.io` custom domain.
