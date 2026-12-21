import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { parse as parseYaml } from "yaml";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repoDir = path.resolve(siteDir, "..");
const generatedDir = path.join(siteDir, ".generated", "site");

test("generates every required bilingual guide", async () => {
  const names = [
    "overview.md",
    "performance.md",
    "configuration.md",
    "introduction.md",
    "architecture.md",
    "troubleshooting.md",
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
    "contributing.md",
    "plugins/auto-finance.md",
    "reference/jobs.md",
  ];
  for (const language of ["zh", "en"]) {
    for (const name of names) await access(path.join(generatedDir, language, name));
  }
});

test("maps mirrored pages back to their canonical repository sources", async () => {
  const sourceMap = JSON.parse(await readFile(path.join(generatedDir, ".source-map.json"), "utf8"));
  assert.equal(sourceMap["zh/overview.md"], "README_ZH.md");
  assert.equal(sourceMap["en/overview.md"], "README.md");
  assert.equal(sourceMap["zh/contributing.md"], "CONTRIBUTING_ZH.md");
  assert.equal(sourceMap["en/contributing.md"], "CONTRIBUTING.md");
  assert.equal(sourceMap["zh/performance.md"], "benchmark/performance/README_ZH.md");
  assert.equal(sourceMap["en/performance.md"], "benchmark/performance/README.md");
  assert.equal(sourceMap["zh/plugins/auto-finance.md"], "plugins/auto-finance/README.md");
  assert.equal(sourceMap["en/plugins/auto-finance.md"], undefined);
  assert.equal(sourceMap["en/reference/jobs.md"], "reme/builtin/config/default.yaml");
});

test("both contribution guides give the same commands", async () => {
  const commands = async (lang) => {
    const guide = await readFile(path.join(generatedDir, lang, "contributing.md"), "utf8");
    return [...guide.matchAll(/^```bash\n([\s\S]*?)^```/gm)].map(([, block]) => block.trim());
  };
  const english = await commands("en");
  assert.ok(english.length > 0);
  assert.deepEqual(await commands("zh"), english);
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
    assert.match(overview, /<h1[^>]*>\s*<img src="\.\.\/figure\/reme_logo\.svg"/);
    const skill = language === "en" ? "reme" : "reme_zh";
    assert.ok(overview.includes(`(https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/${skill}/SKILL.md)`));
    const images = [...overview.matchAll(/<img [^>]*src="(\.\.\/figure\/[^"]+)"/g)];
    assert.ok(images.some(([, src]) => src !== "../figure/reme_logo.svg"), "the overview must include an illustration");
    for (const [, src] of images) await access(path.resolve(generatedDir, language, src));
    for (const page of ["memory_search", "context"]) {
      assert.ok(overview.includes(`(/${language}/${page})`));
    }
  }
});

test("both Shell reports publish the same timings and consistency counts", async () => {
  const rows = async (lang) => {
    const page = await readFile(path.join(generatedDir, lang, "performance.md"), "utf8");
    assert.ok(page.includes("bash benchmark/performance/run.sh --published"));
    const lines = page.split("\n");
    return {
      timings: lines.filter((line) => line.startsWith("| `")),
      checks: lines.filter((line) => /^\| [^|]+ \| \d+\/\d+ /.test(line)).map((line) => line.split("|").slice(2)),
    };
  };
  const english = await rows("en");
  const samples = JSON.parse(await readFile(path.join(repoDir, "benchmark/performance/small.json"), "utf8"));
  assert.equal(english.timings.length, samples.small.length);
  assert.equal(english.checks.length, 4);
  assert.deepEqual(await rows("zh"), english);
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
  const callableJobs = [
    "shell", "apply_patch", "view_image", "python", "upload", "download", "update_frontmatter",
    "search", "list_tags", "traverse", "health_check", "help", "version",
    "manage_reminder", "list_context", "list_projects", "manage_agent",
  ];

  for (const language of ["zh", "en"]) {
    const reference = await readFile(path.join(generatedDir, language, "reference", "jobs.md"), "utf8");
    assert.doesNotMatch(reference, /read_inbox|watch_codex|run_auto_project|run_auto_dream/);
    assert.match(reference, /reme list_context type=session/);
    assert.match(reference, /reme list_projects/);
    assert.doesNotMatch(reference, /reme list_projects action=/);
    const headings = [...reference.matchAll(/^### `([a-z_]+)`$/gm)].map(([, name]) => name);
    assert.deepEqual(headings.sort(), [...callableJobs].sort());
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
      assert.equal(mcp >= 0, job.backend !== "stream" && (job.exposure ?? "tool") === "tool" && !["upload", "download"].includes(name), name);
      if (mcp >= 0) assert.ok(section.indexOf("reme " + name) < mcp, name);
    }
    assert.doesNotMatch(reference, /MCP · `reme_(read|write|edit)`/);
    assert.doesNotMatch(reference, /^reme (read|write|edit)\b/m);
    assert.doesNotMatch(reference, /^### `(?:read|write|edit|chat|tts|asr)`/m);
    assert.match(reference, /reme shell cmd="cat remefs:\/\/project\/mailer\/tue\.md"/);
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

test("links the launch article and the four shipped Skills in both languages", async () => {
  for (const lang of ["zh", "en"]) {
    const page = (name) => readFile(path.join(generatedDir, lang, name + ".md"), "utf8");
    const blog = await page("blog/index");
    assert.match(blog, /^## \[[^\]]+\]\(\.\/reme5\.md\)$/m);
    assert.equal(blog.match(/\(\.\/reme5\.md\)/g)?.length, 1);
    assert.doesNotMatch(blog, /!\[|\(\/(en|zh)\/blog\//);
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

test("the product demo uses the three bilingual tutorial results in order", async () => {
  const examples = JSON.parse(await readFile(path.join(generatedDir, ".vitepress/project-demo.json"), "utf8"));
  const [find, count, verify] = examples;
  assert.equal(examples.length, 3);
  assert.match(find.command, /^reme shell .*grep/);
  assert.equal(find.output.split("\n").length, 3);
  assert.match(count.command, /^reme python/);
  assert.equal(count.output, "2");
  assert.ok(find.command.includes("remefs://project/mailer/*.md"));
  assert.ok(count.command.includes("remefs://project/mailer"));
  assert.ok(verify.command.includes("head -n 1 remefs://project/mailer/tue.md"));
  assert.equal(verify.output, "The server accepted mail 42 before the client timed out.");
});

test("task diagrams are accessible, transparent and shared by both languages", async () => {
  for (const name of ["cover", "files", "hub", "index", "layers", "pipeline", "plugins", "reminders", "scopes"]) {
    const file = `figure/reme5/${name}.svg`;
    const svg = await readFile(path.join(generatedDir, file), "utf8");
    assert.match(svg, /role="img" aria-labelledby="title desc"/);
    assert.match(svg, /<title id="title">[^<]+<\/title>/);
    assert.match(svg, /<desc id="desc">[^<]+<\/desc>/);
    assert.match(svg, /prefers-color-scheme:\s*dark/);
    assert.match(svg, /prefers-reduced-motion:\s*no-preference/);
    assert.doesNotMatch(svg, /<rect [^>]*width="100%"/);
    for (const lang of ["zh", "en"]) {
      const post = await readFile(path.join(generatedDir, lang, "blog/reme5.md"), "utf8");
      assert.ok(post.includes(file), `${lang} article should use ${file}`);
    }
  }
});

test("Job tables explain alternatives and required arguments for each action", async () => {
  for (const lang of ["zh", "en"]) {
    const reference = await readFile(path.join(generatedDir, lang, "reference/jobs.md"), "utf8");
    assert.ok(reference.includes("| `execution_timeout` | `number or null` |"));
    assert.ok(reference.includes("| `notice_id` | `string` | `cancel` / `mark_read` |"));
    assert.ok(reference.includes("| `message` | `object` | `add` |"));
    assert.ok(reference.includes("| `task` | `string` | `update_task` |"));
    assert.match(reference, /\| `query` \| `string` \| (one of|任选其一) \|/);
  }
});
