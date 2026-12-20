import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { runInNewContext } from "node:vm";
import { parse as parseYaml } from "yaml";
import { legacyRoutes } from "../../docs/.vitepress/legacy-routes.mjs";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repoDir = path.resolve(siteDir, "..");
const generatedDir = path.join(siteDir, ".generated", "site");

test("generates every required bilingual guide", async () => {
  const names = [
    "overview.md",
    "configuration.md",
    "introduction.md",
    "file_system.md",
    "shell.md",
    "python.md",
    "integration.md",
    "connector.md",
    "context_agent.md",
    "memory.md",
    "context.md",
    "reminder.md",
    "plugins/index.md",
    "plugins/harness_connector.md",
    "plugins/domain_context_agent.md",
    "deployment.md",
    "reference/skills.md",
    "blog/index.md",
    "blog/reme5.md",
    "index.md",
    "quick_start.md",
    "memory_search.md",
    "auto_memory.md",
    "proactive_runtime.md",
    "contributing.md",
    "plugins/finance-watch.md",
    "plugin_development.md",
    "reference/cli.md",
    "reference/jobs.md",
    "benchmarks/memlens.md",
    "benchmarks/mobilemem.md",
  ];
  for (const language of ["zh", "en"]) {
    for (const name of names) await access(path.join(generatedDir, language, name));
  }
});

test("maps mirrored pages back to their canonical repository sources", async () => {
  const sourceMap = JSON.parse(await readFile(path.join(generatedDir, ".source-map.json"), "utf8"));
  assert.equal(sourceMap["zh/overview.md"], "README_ZH.md");
  assert.equal(sourceMap["en/overview.md"], "README.md");
  assert.equal(sourceMap["zh/plugins/finance-watch.md"], "plugins/finance-watch/README.md");
  assert.equal(sourceMap["en/plugins/finance-watch.md"], undefined);
  assert.equal(sourceMap["en/reference/jobs.md"], "reme/builtin/config/default.yaml");
  for (const language of ["zh", "en"]) {
    for (const benchmark of ["memlens", "mobilemem"]) {
      assert.equal(
        sourceMap[`${language}/benchmarks/${benchmark}.md`],
        `benchmark/${benchmark}/docs/${language}/evaluation.md`,
      );
    }
  }
});

test("preserves legacy MemLens addresses and anchors with a generated redirect", async () => {
  for (const language of ["zh", "en"]) {
    const legacy = await readFile(path.join(generatedDir, language, "memlens_256k_evaluation.md"), "utf8");
    const frontmatter = parseYaml(legacy.split("---")[1]);
    assert.deepEqual(frontmatter.head[0], ["meta", { name: "robots", content: "noindex" }]);
    assert.match(legacy, /\[MemLens-256K\]\(\.\/benchmarks\/memlens\.md\)/);
    let destination;
    runInNewContext(frontmatter.head[1][2], {
      window: { location: { hash: "#evaluation-settings", replace: (value) => { destination = value; } } },
    });
    for (const base of ["/", "/ReMe/"]) {
      for (const extension of ["", ".html"]) {
        const oldUrl = `https://reme-docs.local${base}${language}/memlens_256k_evaluation${extension}`;
        const target = new URL(destination, oldUrl);
        assert.equal(target.pathname, `${base}${language}/benchmarks/memlens`);
        assert.equal(target.hash, "#evaluation-settings");
      }
    }
  }
});

test("legacy guides preserve the site prefix, query and anchor", async () => {
  for (const lang of ["zh", "en"]) {
    for (const [from, to] of [["reference/cli", "integration"], ["memory_as_file", "file_system"], ["reme-blog", "blog/"]]) {
      const page = await readFile(path.join(generatedDir, lang, from + ".md"), "utf8");
      const { head } = parseYaml(page.split("---")[1]);
      const location = { search: "?a=1", hash: "#section", replace: (url) => { location.href = url; } };
      runInNewContext(head[1][2], { window: { location }, location });
      const url = new URL(location.href, `https://example.org/ReMe/${lang}/${from}`);
      assert.equal(url.pathname + url.search + url.hash, `/ReMe/${lang}/${to}?a=1#section`);
    }
    assert.equal(legacyRoutes[lang + "-memory_as_file"], `/${lang}/file_system`);
  }
});

test("archived evaluation links preserve anchors on a pinned revision", async () => {
  for (const language of ["zh", "en"]) {
    for (const name of ["beam", "longmemeval", "memlens", "mobilemem", "pibench", "toolmemory"]) {
      const page = await readFile(path.join(generatedDir, language, "benchmarks", name + ".md"), "utf8");
      const { head } = parseYaml(page.split("---")[1]);
      let target;
      runInNewContext(head[1][2], {
        window: { location: { hash: "#results", replace: (value) => { target = new URL(value); } } },
      });
      assert.equal(target.origin, "https://github.com");
      assert.match(target.pathname, /^\/agentscope-ai\/ReMe\/blob\/[a-f0-9]{40}\/benchmark\//);
      assert.ok(target.pathname.includes(`/benchmark/${name}/`));
      assert.equal(target.hash, "#results");
    }
  }
});

test("publishes the root READMEs as localized project overviews", async () => {
  const english = await readFile(path.join(generatedDir, "en/overview.md"), "utf8");
  const chinese = await readFile(path.join(generatedDir, "zh/overview.md"), "utf8");
  assert.match(english, /^---\ntitle: ReMe Overview/m);
  assert.match(chinese, /^---\ntitle: ReMe 项目介绍/m);
  assert.match(english, /href="\/zh\/overview"/);
  assert.match(chinese, /href="\/en\/overview"/);
  for (const [language, overview] of [["en", english], ["zh", chinese]]) {
    // Shell comments inside fenced examples are not Markdown headings.
    const prose = overview.replace(/^```[^\n]*\n[\s\S]*?^```[ \t]*$/gm, "");
    assert.equal(prose.match(/^(?:# |<h1\b)/gm)?.length, 1);
    assert.match(overview, /<h1[^>]*>\s*<img src="\/reme-icon\.svg"/);
    const skill = language === "en" ? "reme" : "reme_zh";
    assert.ok(overview.includes(`(https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/${skill}/SKILL.md)`));
    const image = overview.match(/<img [^>]*src="(\.\.\/figure\/[^"]+)"/);
    assert.ok(image, "the overview must reference a local illustration");
    await access(path.resolve(generatedDir, language, image[1]));
    for (const page of ["memory_search", "context"]) {
      assert.ok(overview.includes(`(https://reme.agentscope.io/${language}/${page})`));
    }
  }
});

test("uses the default CLI for text operations in both languages", async () => {
  for (const lang of ["zh", "en"]) {
    for (const page of ["overview", "quick_start", "integration"]) {
      const text = await readFile(path.join(generatedDir, lang, page + ".md"), "utf8");
      assert.doesNotMatch(text, /\breme (?:read|write|edit)\b|\bjob=(?:read|write|edit)\b/);
      assert.match(text, /^reme shell\b/m);
      assert.match(text, /\breme apply_patch\b/);
    }
  }
});

test("generates only callable Jobs from the default and file system presets", async () => {
  const files = parseYaml(await readFile(path.join(repoDir, "reme/builtin/config/file_system.yaml"), "utf8"));
  const config = parseYaml(await readFile(path.join(repoDir, "reme/builtin/config/default.yaml"), "utf8"));
  assert.equal(config.extends, "file_system");
  const jobs = { ...files.jobs };
  for (const [name, job] of Object.entries(config.jobs)) jobs[name] = { ...jobs[name], ...job };
  const callableJobs = Object.entries(jobs)
    .filter(([, job]) => job.enabled !== false && job.enable_serve !== false && !["background", "cron"].includes(job.backend))
    .map(([name]) => name);

  for (const language of ["zh", "en"]) {
    const reference = await readFile(path.join(generatedDir, language, "reference", "jobs.md"), "utf8");
    assert.doesNotMatch(reference, /read_inbox|watch_codex|run_auto_project|run_auto_dream/);
    assert.match(reference, /reme list_context type=session/);
    assert.match(reference, /reme list_projects/);
    assert.doesNotMatch(reference, /reme list_projects action=/);
    for (const job of callableJobs) assert.ok(reference.includes(`### ${"`"}${job}${"`"}`), job);
    for (const name of callableJobs) {
      const section = reference.split("### `" + name + "`")[1].split("\n##")[0];
      assert.ok(section.includes("reme " + name), name);
      assert.equal(section.includes("file_system · default"), name in files.jobs, name);
      if (name === "upload" || name === "download") {
        assert.match(section, /\| `local_path` \| `string` \| (yes|是) \|/);
        assert.match(section, /integration.md#file-transfers/);
        assert.doesNotMatch(section, /data_base64/);
      }
      const mcp = section.indexOf("MCP · `reme_" + name + "`");
      const job = jobs[name];
      assert.equal(mcp >= 0, job.backend !== "stream" && job.enable_serve !== false && job.enable_tool !== false && !["upload", "download"].includes(name), name);
      if (mcp >= 0) assert.ok(section.indexOf("reme " + name) < mcp, name);
    }
    assert.doesNotMatch(reference, /MCP · `reme_(read|write|edit)`/);
    assert.doesNotMatch(reference, /^reme (read|write|edit)\b/m);
    assert.doesNotMatch(reference, /^### `(?:read|write|edit|chat|tts|asr)`/m);
    assert.match(reference, /reme shell cmd="cat remefs:\/\/project\/tue\.md"/);
    assert.match(reference, /reme apply_patch < changes\.patch/);
    assert.match(reference, /reme upload local_path=/);
    assert.match(reference, /reme download remefs_path=/);
    assert.doesNotMatch(reference, /^reme reme_/m);
    assert.ok(reference.includes("execution_timeout"), "keeps execution and client timeouts distinct");
  }
});

test("keeps generated content disposable and excludes internal plans", async () => {
  await assert.rejects(access(path.join(generatedDir, "plans")));
  await access(path.join(generatedDir, ".vitepress", "config.mts"));
  assert.deepEqual(
    await readFile(path.join(generatedDir, "public", "reme-icon.svg")),
    await readFile(path.join(siteDir, "public", "favicon.svg")),
  );
  assert.equal(
    (await readFile(path.join(generatedDir, "public", "CNAME"), "utf8")).trim(),
    "reme.agentscope.io",
  );
});

test("maps every legacy query-string document ID to a generated page", async () => {
  assert.equal(legacyRoutes["en-quick_start"], "/en/quick_start");
  assert.equal(legacyRoutes["agents-guide"], "https://github.com/agentscope-ai/ReMe/blob/main/AGENTS.md");

  for (const [id, route] of Object.entries(legacyRoutes)) {
    if (route.startsWith("https://")) continue;
    assert.match(route, /^\/(?:zh|en)\//, id);
    const relative = route.endsWith("/") ? `${route.slice(1)}index.md` : `${route.slice(1)}.md`;
    await access(path.join(generatedDir, relative));
  }
});

test("links the launch article and the four shipped Skills in both languages", async () => {
  for (const lang of ["zh", "en"]) {
    const page = (name) => readFile(path.join(generatedDir, lang, name + ".md"), "utf8");
    assert.match(await page("blog/index"), /\(\.\/reme5\.md\)/);
    const post = await page("blog/reme5");
    for (const topic of ["harness_connector", "domain_context_agent"]) {
      assert.ok(post.includes(`../plugins/${topic}.md`));
    }
    const skills = await page("reference/skills");
    for (const name of ["reme", "record-skill", "index-skill", "reminder_skill"]) {
      assert.ok(skills.includes(`/${name}${lang === "zh" ? "_zh" : ""}/SKILL.md`));
    }
  }
});
