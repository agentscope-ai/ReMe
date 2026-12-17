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
    "services.md",
    "docker.md",
    "operations.md",
    "integrations.md",
    "plugin_development.md",
    "faq.md",
    "reference/cli.md",
    "reference/jobs.md",
    "benchmarks/memlens.md",
    "benchmarks/mobilemem.md",
  ];
  for (const language of ["zh", "en"]) {
    for (const name of names) await access(path.join(generatedDir, language, name));
  }
  await access(path.join(generatedDir, "zh/integrations/claude-code.md"));
  await access(path.join(generatedDir, "en/integrations/claude-code.md"));
  await access(path.join(generatedDir, "en/integrations/codex.md"));
  await access(path.join(generatedDir, "zh/integrations/codex.md"));
  await access(path.join(generatedDir, "en/integrations/qoder.md"));
  await access(path.join(generatedDir, "zh/integrations/qoder.md"));
  await access(path.join(generatedDir, "en/integrations/zcode.md"));
  await access(path.join(generatedDir, "zh/integrations/zcode.md"));
  await access(path.join(generatedDir, "en/integrations/gemini-cli.md"));
  await access(path.join(generatedDir, "zh/integrations/gemini-cli.md"));
  await access(path.join(generatedDir, "zh/integrations/hermes.md"));
  await access(path.join(generatedDir, "en/integrations/hermes.md"));
  await access(path.join(generatedDir, "zh/integrations/dsh.md"));
  await access(path.join(generatedDir, "en/integrations/dsh.md"));
  await access(path.join(generatedDir, "zh/integrations/openclaw.md"));
  await access(path.join(generatedDir, "en/integrations/openclaw.md"));
  await access(path.join(generatedDir, "public/figures/dsh/reme-status-overview.png"));
  for (const name of ["qwenpaw.png", "deepseek-harness.svg", "openclaw.svg", "claude-code.png", "hermes.svg", "zvec.ico", "faiss.png"]) {
    await access(path.join(generatedDir, "public/ecosystem", name));
  }
});

test("maps mirrored pages back to their canonical repository sources", async () => {
  const sourceMap = JSON.parse(await readFile(path.join(generatedDir, ".source-map.json"), "utf8"));
  assert.equal(sourceMap["zh/overview.md"], "README_ZH.md");
  assert.equal(sourceMap["en/overview.md"], "README.md");
  assert.equal(sourceMap["en/integrations/dsh.md"], "integrations/dsh/README.md");
  assert.equal(sourceMap["zh/integrations/openclaw.md"], "integrations/openclaw/README_ZH.md");
  assert.equal(sourceMap["en/integrations/claude-code.md"], "integrations/claude_code/README.md");
  assert.equal(sourceMap["zh/integrations/claude-code.md"], "integrations/claude_code/README_ZH.md");
  assert.equal(sourceMap["en/integrations/codex.md"], "integrations/codex/README.md");
  assert.equal(sourceMap["zh/integrations/codex.md"], "integrations/codex/README_ZH.md");
  assert.equal(sourceMap["en/integrations/qoder.md"], "integrations/qoder/README.md");
  assert.equal(sourceMap["zh/integrations/qoder.md"], "integrations/qoder/README_ZH.md");
  assert.equal(sourceMap["en/integrations/zcode.md"], "integrations/zcode/README.md");
  assert.equal(sourceMap["zh/integrations/zcode.md"], "integrations/zcode/README_ZH.md");
  assert.equal(sourceMap["en/integrations/gemini-cli.md"], "integrations/gemini_cli/README.md");
  assert.equal(sourceMap["zh/integrations/gemini-cli.md"], "integrations/gemini_cli/README_ZH.md");
  assert.equal(sourceMap["en/integrations/hermes.md"], "integrations/hermes_agent/README.md");
  assert.equal(sourceMap["zh/plugins/lme.md"], "plugins/lme/README_ZH.md");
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

test("publishes the canonical benchmark chart for both blog languages", async () => {
  const name = "memlens-256k-four-models-judge.svg";
  const source = await readFile(path.join(repoDir, "benchmark/memlens/docs/figure", name), "utf8");
  const published = await readFile(path.join(generatedDir, "public/figures/benchmarks/memlens", name), "utf8");
  assert.equal(published, source);
});

test("publishes the root READMEs as localized project overviews", async () => {
  const english = await readFile(path.join(generatedDir, "en/overview.md"), "utf8");
  const chinese = await readFile(path.join(generatedDir, "zh/overview.md"), "utf8");
  assert.match(english, /^---\ntitle: ReMe Overview/m);
  assert.match(chinese, /^---\ntitle: ReMe 项目介绍/m);
  assert.match(english, /href="\/zh\/overview"/);
  assert.match(chinese, /href="\/en\/overview"/);
  for (const [language, overview] of [["en", english], ["zh", chinese]]) {
    assert.equal(overview.match(/^(?:# |<h1\b)/gm)?.length, 1);
    const image = overview.match(/<img [^>]*src="(\.\.\/figure\/[^"]+)"/);
    assert.ok(image, "the overview must reference a local illustration");
    await access(path.resolve(generatedDir, language, image[1]));
    for (const page of ["memory_search", "blog_20260920"]) {
      assert.ok(overview.includes(`(https://reme.agentscope.io/${language}/${page})`));
    }
  }
});

test("keeps Claude Code language switches on the documentation site", async () => {
  const english = await readFile(path.join(generatedDir, "en/integrations/claude-code.md"), "utf8");
  const chinese = await readFile(path.join(generatedDir, "zh/integrations/claude-code.md"), "utf8");
  assert.match(english, /\[中文说明\]\(\/zh\/integrations\/claude-code\)/);
  assert.match(chinese, /\[English\]\(\/en\/integrations\/claude-code\)/);
  assert.doesNotMatch(english, /\]\([^)]*README_ZH\.md\)/);
  assert.doesNotMatch(chinese, /\]\([^)]*README\.md\)/);
});

test("keeps Qoder language switches on the documentation site", async () => {
  const english = await readFile(path.join(generatedDir, "en/integrations/qoder.md"), "utf8");
  const chinese = await readFile(path.join(generatedDir, "zh/integrations/qoder.md"), "utf8");
  assert.match(english, /\[中文说明\]\(\/zh\/integrations\/qoder\)/);
  assert.match(chinese, /\[English\]\(\/en\/integrations\/qoder\)/);
  assert.doesNotMatch(english, /\]\([^)]*README_ZH\.md\)/);
  assert.doesNotMatch(chinese, /\]\([^)]*README\.md\)/);
});

test("keeps ZCode language switches on the documentation site", async () => {
  const english = await readFile(path.join(generatedDir, "en/integrations/zcode.md"), "utf8");
  const chinese = await readFile(path.join(generatedDir, "zh/integrations/zcode.md"), "utf8");
  assert.match(english, /\[中文说明\]\(\/zh\/integrations\/zcode\)/);
  assert.match(chinese, /\[English\]\(\/en\/integrations\/zcode\)/);
  assert.doesNotMatch(english, /\]\([^)]*README_ZH\.md\)/);
  assert.doesNotMatch(chinese, /\]\([^)]*README\.md\)/);
});

test("keeps Gemini CLI language switches on the documentation site", async () => {
  const english = await readFile(path.join(generatedDir, "en/integrations/gemini-cli.md"), "utf8");
  const chinese = await readFile(path.join(generatedDir, "zh/integrations/gemini-cli.md"), "utf8");
  assert.match(english, /\[中文说明\]\(\/zh\/integrations\/gemini-cli\)/);
  assert.match(chinese, /\[English\]\(\/en\/integrations\/gemini-cli\)/);
  assert.doesNotMatch(english, /\]\([^)]*README_ZH\.md\)/);
  assert.doesNotMatch(chinese, /\]\([^)]*README\.md\)/);
});

test("publishes OpenClaw and Hermes integration figures with site-safe links", async () => {
  for (const [page, integration] of [
    ["en/integrations/openclaw.md", "openclaw"],
    ["zh/integrations/openclaw.md", "openclaw"],
    ["en/integrations/hermes.md", "hermes"],
  ]) {
    const content = await readFile(path.join(generatedDir, page), "utf8");
    const images = [...content.matchAll(/!\[[^\]]*\]\(([^)]+)\)/g)];
    assert.ok(images.length, `${page}: screenshots must exist`);
    for (const [, source] of images) {
      assert.ok(source.startsWith(`/figures/${integration}/`), `${page}: ${source}`);
      await access(path.join(generatedDir, "public", source.slice(1)));
    }
  }
  const hermesEnglish = await readFile(path.join(generatedDir, "en/integrations/hermes.md"), "utf8");
  assert.match(hermesEnglish, /\(\/zh\/integrations\/hermes\)/);
});

test("uses the default CLI for text operations in both languages", async () => {
  for (const lang of ["zh", "en"]) {
    for (const page of ["overview", "quick_start", "reference/cli", "integrations"]) {
      const text = await readFile(path.join(generatedDir, lang, page + ".md"), "utf8");
      assert.doesNotMatch(text, /\breme (?:read|write|edit)\b|\bjob=(?:read|write|edit)\b/);
      assert.match(text, /^reme shell\b/m);
      assert.match(text, /\breme apply_patch\b/);
    }
  }
});

test("generates only callable Jobs across the Studio inheritance chain", async () => {
  const files = parseYaml(await readFile(path.join(repoDir, "reme/builtin/config/file_system.yaml"), "utf8"));
  const config = parseYaml(await readFile(path.join(repoDir, "reme/builtin/config/default.yaml"), "utf8"));
  const studio = parseYaml(await readFile(path.join(repoDir, "reme/builtin/config/studio.yaml"), "utf8"));
  assert.equal(config.extends, "file_system");
  assert.equal(studio.extends, "default");
  const jobs = { ...files.jobs };
  for (const preset of [config, studio]) {
    for (const [name, job] of Object.entries(preset.jobs)) jobs[name] = { ...jobs[name], ...job };
  }
  const callableJobs = Object.entries(jobs)
    .filter(([, job]) => job.enable_serve !== false && !["background", "cron"].includes(job.backend))
    .map(([name]) => name);

  for (const language of ["zh", "en"]) {
    const reference = await readFile(path.join(generatedDir, language, "reference", "jobs.md"), "utf8");
    assert.doesNotMatch(reference, /read_inbox|watch_codex|run_dream_project/);
    assert.match(reference, /reme list_context type=session/);
    assert.match(reference, /reme list_projects/);
    assert.doesNotMatch(reference, /reme list_projects action=/);
    for (const job of callableJobs) assert.ok(reference.includes(`### ${"`"}${job}${"`"}`), job);
    for (const name of callableJobs) {
      const section = reference.split("### `" + name + "`")[1].split("\n##")[0];
      if (name === "read" || name === "write") {
        assert.ok(section.includes("Studio · `POST /" + name + "`"), name);
      } else {
        assert.ok(section.includes("reme " + name), name);
      }
      if (name === "upload" || name === "download") {
        assert.match(section, /\| `local_path` \| `string` \| (yes|是) \|/);
        assert.match(section, /services.md#file-transfers/);
        assert.doesNotMatch(section, /data_base64/);
      }
      const mcp = section.indexOf("MCP · `reme_" + name + "`");
      const job = jobs[name];
      assert.equal(mcp >= 0, job.backend !== "stream" && job.enable_serve !== false && job.enable_tool !== false, name);
      if (mcp >= 0) assert.ok(section.indexOf("reme " + name) < mcp, name);
    }
    assert.doesNotMatch(reference, /MCP · `reme_(read|write|edit)`/);
    assert.doesNotMatch(reference, /^reme (read|write|edit)\b/m);
    assert.doesNotMatch(reference, /^### `edit`/m);
    assert.match(reference, /reme shell cmd="cat remefs:\/\/daily\/plan\.md"/);
    assert.match(reference, /reme apply_patch < changes\.patch/);
    assert.match(reference, /reme start config=studio jobs\.tts\.enabled=true/);
    assert.match(reference, /reme upload local_path=/);
    assert.match(reference, /reme download remefs_path=/);
    assert.doesNotMatch(reference, /^reme reme_/m);
    assert.ok(reference.includes("execution_timeout"), "keeps execution and client timeouts distinct");
  }
});

test("keeps generated content disposable and excludes internal plans", async () => {
  await assert.rejects(access(path.join(generatedDir, "plans")));
  await access(path.join(generatedDir, ".vitepress", "config.mts"));
  await access(path.join(generatedDir, "public", "reme-icon.svg"));
  await access(path.join(generatedDir, "public", "reme-logo.svg"));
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
