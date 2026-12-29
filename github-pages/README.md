# ReMe documentation site

VitePress builds the English and Chinese guides from [`docs/`](../docs/) and the [repository sources](../CONTRIBUTING.md#documentation). Edit those files directly. The build replaces `.generated/site/` and `dist/`.

## Run locally

Use Python 3.11+ and Node.js 22.13 or later. From the repository root, run the following commands.

```bash
python -m pip install -e ".[core]" -e ./plugins/auto-finance
cd github-pages
npm ci
npm run dev
```

Open the URL printed by VitePress. Restart the server after editing a source file to regenerate the preview.

## Add or update a guide

1. Edit the corresponding pages in [Chinese](../docs/zh/) and [English](../docs/en/). For a page maintained outside `docs/`, register its source in `externalDocuments` in [generate-content.mjs](./scripts/generate-content.mjs).
2. Add new guides to the appropriate group in [routes.mjs](../docs/.vitepress/routes.mjs). Keep navigation labels and placeholders in sync in [zh.json](../docs/.vitepress/i18n/zh.json) and [en.json](../docs/.vitepress/i18n/en.json).
3. Link to the source file, such as `../../CONTRIBUTING_ZH.md` from `docs/zh/developers.md`. The site maps it to the public route. For generated pages without a source guide, use the public URL, such as [Skills](https://reme.agentscope.io/zh/prompts/skills).

The homepage demo combines the `#pypi` and `#file-system` commands from `installation.md`. Keep both READMEs in sync with the guide for installation, startup and verification. The homepage also uses the notes, commands and results in `quick_start.md`. Keep the paired `bash` and `text` blocks identical across languages. Run the demo in a fresh workspace after edits.

For technical illustrations, edit [figures.mjs](./scripts/figures.mjs), run `npm run figures` and include the resulting [SVGs](../docs/figure/). Check both themes and reduced motion. The ReMe wordmark and interactive homepage illustration are maintained separately.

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

Check both languages on desktop and mobile. Follow a sidebar link, search for the page title and compare **Copy Markdown** with the page’s `llms.txt`. [Guide checks](./scripts/check_guides.py) parse the examples in both languages. They check Python imports, plugin package lists, configuration and Job arguments without starting a model or executing the documented commands. The build verifies routes, anchors, images, source links and text exports.

The [Pages workflow](../.github/workflows/deploy-docs.yml) publishes `dist/` to [reme.agentscope.io](https://reme.agentscope.io/) on matching changes to `main`. For a manual deployment from `gh-pages`, source links use the deployed commit so they keep working after the temporary branch is removed.
