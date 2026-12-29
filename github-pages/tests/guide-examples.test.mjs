import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";
import test from "node:test";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { parse } from "yaml";
import { sections } from "../../docs/.vitepress/routes.mjs";
import { messages } from "../../docs/.vitepress/i18n/index.mjs";

const site = new URL("../.generated/site/", import.meta.url);
const read = (path) => readFile(new URL(path, site), "utf8");

test("each published guide belongs to one tab and shares explicit section IDs across languages", async () => {
  const files = Object.values(sections).flatMap(groups => Object.values(groups).flat())
    .map(slug => slug.replace(/\/$/, "/index") + ".md").sort();
  const explicitIds = source => [...source.matchAll(/^#{1,6} .+ \{#([^}]+)\}$/gm)].map(match => match[1]).sort();
  const ids = new Map();
  for (const lang of Object.keys(messages)) {
    const contents = await readdir(new URL(lang + "/", site), { recursive: true });
    const articles = contents.filter(name => name.endsWith(".md") && !["index.md", "traffic.md"].includes(name));
    assert.deepEqual(articles.sort(), files, lang);
    for (const file of files) {
      const keys = explicitIds(await read(lang + "/" + file));
      assert.equal(new Set(keys).size, keys.length, `duplicate section ID in ${lang}/${file}`);
      if (ids.has(file)) assert.deepEqual(keys, ids.get(file), file);
      ids.set(file, keys);
    }
  }
});

test("the application validates guide configuration examples before startup", () => {
  const root = fileURLToPath(new URL("../../", import.meta.url));
  execFileSync("python", ["github-pages/scripts/check_guides.py"], {
    cwd: root, env: { ...process.env, PYTHONPATH: root },
  });
});

for (const lang of ["zh", "en"]) {
  const guide = (name) => read(lang + "/" + name + ".md");

  test(lang + " docs reserve patch versions for the exact framework dependency", async () => {
    const project = await readFile(new URL("../../pyproject.toml", import.meta.url), "utf8");
    const pin = project.match(/"reme-app==\d+\.\d+\.\d+"/)?.[0];
    assert.ok(pin, "expected a pinned reme-app dependency");
    // Ignore IP addresses, paths and link destinations.
    const patchVersion = /(?<![\w./])v?\d+\.\d+\.(?:\d+|x)\b(?!\.\d)/i;
    assert.doesNotMatch(JSON.stringify(messages[lang]), patchVersion);
    const files = await readdir(new URL(lang + "/", site), { recursive: true });
    for (const file of files.filter((name) => name.endsWith(".md"))) {
      const source = await read(lang + "/" + file);
      const text = source.replace(/https?:\/\/[^\s)]+/g, "");
      assert.doesNotMatch(text.replaceAll(pin, ""), patchVersion, file);
    }
  });

  test(lang + " prompt export keeps individual tasks and shares identical instructions", async () => {
    const markdown = await guide("prompts");
    const { agents, tools } = JSON.parse(await read(".vitepress/agents-" + lang + ".json"));
    assert.equal(tools.read_inbox.access, "batch");
    for (const tip of [messages[lang].prompt.guide.batch, messages[lang].prompt.guide.verify.batch]) {
      assert.equal(markdown.split(tip).length - 1, 1, "shared batch guidance belongs in the introduction");
    }
    for (const { panels, target } of Object.values(agents)) {
      assert.ok(markdown.includes(target));
      assert.ok(markdown.includes(panels.query.source));
      assert.equal(markdown.split(panels.system.source).length - 1, 1);
    }
    for (const name of ["shell", "reminder_inbox", "reminder_outbox"]) {
      assert.ok(tools[name].scopeNote && markdown.includes(tools[name].scopeNote));
    }
  });

  test(lang + " read-only example also disables Python inside Shell", async () => {
    const yaml = (await guide("runtime")).match(/^```yaml\n([\s\S]*?)^```/m);
    const { service, components, jobs } = parse(yaml[1]);
    assert.equal(components.file_system.default.settings.read_only, true);
    assert.equal(jobs.python.enabled, false);
    assert.equal(service.port, 2444);
    assert.deepEqual(components.file_system.default.settings.commands, ["cat", "ls", "rg"]);
    assert.deepEqual(jobs.shell.steps[0].settings.read_paths, ["project_dir"]);
    assert.deepEqual(jobs.shell.steps[0].settings.write_paths, []);
  });

  test(lang + " generated queries use the same paths and IDs as the exercises", async () => {
    const [jobs, context, search] = await Promise.all(["reference/jobs", "context", "memory_search"].map(guide));
    const queries = context.match(/^reme list_context type=(?:session harness|project project_name)=.+$/gm);
    assert.equal(queries?.length, 2);
    for (const query of queries) {
      assert.ok(jobs.includes(query), query);
    }
    const tags = search.match(/^reme list_tags path=\S+/m)[0];
    assert.ok(jobs.includes(tags), tags);
  });
}
