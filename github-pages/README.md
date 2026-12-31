# ReMe documentation site

VitePress builds the English and Chinese guides from [`docs/`](../docs/) and the [repository sources](../CONTRIBUTING.md#documentation). Edit those files directly. The build replaces `.generated/site/` and `dist/`.

The site root redirects to the [English homepage](https://reme.agentscope.io/en/) regardless of browser language. Link directly to the [Chinese homepage](https://reme.agentscope.io/zh/) for Chinese readers.

## Run locally

Use Python 3.11+ and Node.js 22.13 or later. From the repository root, run the following commands.

```bash
python -m pip install -e ".[core]" -e ./plugins/auto-finance
cd github-pages
npm ci
npm run dev
```

Open the URL printed by VitePress. Restart the server after editing a source file to regenerate the preview.

## Choose a section

Use the [page inventory](../docs/plans/docs-review.md) to find the question each guide answers and the code behind it. Keep a procedure in one place and link to the relevant step from other pages.

| Section | Reader’s goal |
| --- | --- |
| Quick Start | Install ReMe and verify a first result in a fresh workspace. |
| Guides | Complete a task, configure a service or diagnose a problem. |
| How it works | Trace a request through Python and Rust and understand what gets stored. |
| Developers | Extend a plugin, route or agent and test it outside the checkout. |
| Prompts | Inspect the exact agent instructions, tools and packaged Skills. |
| Benchmarks & Research | Check a metric or reproduce an experiment at the recorded revision. |
| Blog | Follow a complete example across features. |

## Add or update a guide

1. Edit the corresponding pages in [Chinese](../docs/zh/) and [English](../docs/en/). For a page maintained outside `docs/`, register its source in `externalDocuments` in [generate-content.mjs](./scripts/generate-content.mjs).
2. Register a guide once in [routes.mjs](../docs/.vitepress/routes.mjs). The first page opens the tab. The same order drives the sidebar, `llms.txt` and `llms-full.txt`. Set the page title in its H1 or `title` frontmatter. Keep the navigation labels and placeholders in sync in [zh.json](../docs/.vitepress/i18n/zh.json) and [en.json](../docs/.vitepress/i18n/en.json).
3. Link to the source file, such as `../../CONTRIBUTING_ZH.md` from `docs/zh/developers.md`. The site maps it to the public route. For generated pages without a source guide, use the public URL, such as [Skills](https://reme.agentscope.io/zh/prompts/skills).

The homepage demo combines the `#pypi` and `#file-system` commands from `installation.md`. Keep both READMEs in sync with the guide for installation, startup and verification. The homepage also uses the notes, commands and results in `quick_start.md`. Keep the paired `bash` and `text` blocks identical across languages. Run the demo in a fresh workspace after edits.

## Make examples and figures readable

- Give corresponding sections the same explicit anchor, such as `{#stream}`. Use the same runnable code in both languages and translate the explanation of the expected result.
- Use short, plain table headers. On narrow screens, tables with three or more columns show each record with its field names. Right-align at least two numeric columns (`---:`) to keep a comparison side by side with the first column pinned.
- Edit [figures.mjs](./scripts/figures.mjs), run `npm run figures` and include the resulting [SVGs](../docs/figure/). Keep the canvas transparent, labels in English and the Markdown alt text in the reader’s language. Check both themes, reduced motion and the zoomed view on a phone. The ReMe wordmark and interactive homepage illustration are maintained separately.

## Preview generated references

[generate-content.mjs](./scripts/generate-content.mjs) runs [reference.py](./scripts/reference.py) to export localized prompts, packaged Skills, tool descriptions and input schemas from the same Python code that ReMe uses at runtime. The site build needs the separately installed [Auto Finance plugin](../plugins/auto-finance/README.md) to include its agent. The exporter reads the configuration without starting collectors or calling a model.

[agent-reference.mjs](./scripts/agent-reference.mjs) renders the exported text as HTML and Markdown. The tool catalog includes private batch tools that the public Job API omits. Task templates keep their placeholders until runtime.

For live edits, run one of these commands from `github-pages/`.

| Command | Effect |
| --- | --- |
| `npm run watch:prompts` | Start a preview or print the URL of the running instance. |
| `npm run restart:prompts` | Rebuild the preview and start it in this terminal. |
| `npm run stop:prompts` | Stop the watcher for this checkout. |

The [watcher](./scripts/watch-prompts.mjs) tries port 4187 first. It watches the installation and quick start examples, translation dictionaries, packaged Skills, Python and YAML in ReMe and Auto Finance, and the reference scripts. If generation fails, the last valid preview stays available. Restart for changes to the theme or routes.

## Validate and publish

Stop the development server and run the checks in order from `github-pages/`. Tests and builds share the generated source tree.

```bash
npm test
npm run build
npm run preview
```

Check both languages on desktop and mobile. Follow a sidebar link, search for the page title and compare **Copy Markdown** with the page’s `llms.txt`. [Guide checks](./scripts/check_guides.py) parse the examples in both languages. They check Python imports, plugin package lists, configuration and Job arguments without starting a model or executing the documented commands. The build verifies page coverage, tab order, links and anchors in both languages, images, source links and text exports.

The [Pages workflow](../.github/workflows/deploy-docs.yml) publishes `dist/` to [reme.agentscope.io](https://reme.agentscope.io/) on matching changes to `main`. For a manual deployment from `gh-pages`, source links use the deployed commit so they keep working after the temporary branch is removed.
