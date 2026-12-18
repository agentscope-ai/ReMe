# ReMe documentation site

This package builds the VitePress site published at <https://reme.agentscope.io>. The canonical documentation lives in
`docs/`. Selected guides and repository READMEs are mirrored into a disposable
source tree during the build. Do not edit `.generated/` or `dist/`.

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
- `plugins/finance-watch/README.md`: Chinese Finance Watch guide. The English guide lives in `docs/en/plugins/finance-watch.md`
- `docs/{zh,en}/blog/`: localized blog indexes and articles
- `reme/builtin/skills/`: source for the generated bilingual Skill reference
- `scripts/generate-content.mjs`: source mirroring and reference generation

When adding a canonical guide, add both `docs/zh/<name>.md` and `docs/en/<name>.md`, then include it in the appropriate
sidebar in `docs/.vitepress/config.mts`. Add repository-owned guides to `externalDocuments` in the generator rather than
duplicating their full content under `docs/`.

Existing benchmark routes redirect to the archived reports at a fixed Git revision.
The previous `/{language}/memlens_256k_evaluation` address redirects to the MemLens page while preserving its anchor.

## Deployment

`.github/workflows/deploy-docs.yml` uses the reusable documentation build workflow and publishes `dist/` to GitHub
Pages. `public/CNAME` preserves the `reme.agentscope.io` custom domain.
