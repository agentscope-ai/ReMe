# ReMe documentation site

This package builds the VitePress site published at <https://reme.agentscope.io>. The canonical documentation lives in
`docs/` and each benchmark's `docs/` directory; selected guides and repository READMEs are mirrored into a disposable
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

The development server prints its local URL. Restart it after changing a mirrored guide or `reme/config/default.yaml`
so the generated source tree and Job reference are refreshed. Changes under `docs/` are also refreshed on restart.

## Validation

```bash
npm test
npm run build
npm run preview
```

The test suite verifies bilingual core pages, canonical-source mappings, generated Job coverage, and disposable output.
After rendering, the build checks internal link destinations and HTML fragments, including same-page and
percent-encoded Chinese anchors. A missing section fails the build and reports the source page and link.
External sites and fragments inside non-HTML assets are not checked.
The production build is written to `github-pages/dist/` for the GitHub Pages workflow.

## Sources

- `docs/`: canonical guides, VitePress configuration, theme, and brand assets
- `reme/config/default.yaml`: generated callable Job reference
- `integrations/{dsh,openclaw}/README*.md`: TypeScript host plugins
- `plugins/*/README*.md`: plugin guides
- `benchmark/*/README*.md`: benchmark guides
- `benchmark/{memlens,mobilemem}/docs/{en,zh}/evaluation.md`: multimodal evaluation settings and results
- `benchmark/memlens/docs/figure/`: multimodal evaluation charts
- `scripts/generate-content.mjs`: source mirroring and reference generation

When adding a canonical guide, add both `docs/zh/<name>.md` and `docs/en/<name>.md`, then include it in the appropriate
sidebar in `docs/.vitepress/config.mts`. Add repository-owned guides to `externalDocuments` in the generator rather than
duplicating their full content under `docs/`.

MemLens and MobileMem evaluation notes are published at `/{language}/benchmarks/{memlens,mobilemem}`. Repository-relative
links to these sources resolve to their site pages, and MemLens figures are copied to `/figures/benchmarks/memlens/`.
The previous `/{language}/memlens_256k_evaluation` address redirects to the MemLens page while preserving its anchor.

## Deployment

`.github/workflows/deploy-docs.yml` uses the reusable documentation build workflow and publishes `dist/` to GitHub
Pages. `public/CNAME` preserves the `reme.agentscope.io` custom domain.
