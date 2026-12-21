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
- `reme/builtin/skills/`: source for the generated bilingual Skill reference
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
