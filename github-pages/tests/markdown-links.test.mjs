import assert from "node:assert/strict";
import { access, readFile, readdir } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { mapMarkdownTargets } from "../../docs/.vitepress/markdown-links.mjs";
import { languages } from "../../docs/.vitepress/i18n/index.mjs";

const repo = fileURLToPath(new URL("../../", import.meta.url));

test("export links in prose and HTML without rewriting runnable examples or prompts", () => {
  const examples = [
    "`[inline](./inline.md)`",
    "```bash [Shell]\necho '[reference](./x.md)'\n```",
    '~~~~text\n```md\n<img src="example.png">\n```\n~~~~',
  ].join("\n");
  const source = '[Read `help`](../guide.md#help) ![diagram](x.svg) <a href="index.md">Home</a>';
  const result = mapMarkdownTargets(source + "\n" + examples, url => "abs/" + url);
  assert.equal(result, '[Read `help`](abs/../guide.md#help) ![diagram](abs/x.svg) <a href="abs/index.md">Home</a>\n' + examples);
});

test("links from repository guides also resolve before site generation", async () => {
  const files = ["README.md", "README_ZH.md", "CONTRIBUTING.md", "CONTRIBUTING_ZH.md",
    "github-pages/README.md", "app/README.md", "app/README_ZH.md", "engine/README.md", "engine/README_ZH.md",
    "benchmark/performance/README.md", "benchmark/performance/README_ZH.md", "plugins/auto-finance/README.md"];
  for (const language of languages) {
    const dir = path.join("docs", language);
    const names = await readdir(path.join(repo, dir), { recursive: true });
    files.push(...names.filter(name => name.endsWith(".md")).map(name => path.join(dir, name)));
  }
  const missing = [];
  for (const file of files) {
    const links = new Set();
    mapMarkdownTargets(await readFile(path.join(repo, file), "utf8"), url => {
      if (!URL.canParse(url) && !url.startsWith("#")) links.add(url.split(/[?#]/)[0]);
      return url;
    });
    for (const link of links) {
      await access(path.resolve(repo, path.dirname(file), decodeURIComponent(link)))
        .catch(() => missing.push(file + " → " + link));
    }
  }
  assert.deepEqual(missing, []);
});
