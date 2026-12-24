import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { parse as parseYaml } from "yaml";
import { figures } from "../scripts/figures.mjs";
import { formatPrompt, inheritedPrompt, localizedParameters } from "../scripts/agent-reference.mjs";
import { messages } from "../../docs/.vitepress/i18n/index.mjs";
import { alternatives, parameterMode, parameterRows } from "../../docs/.vitepress/theme/tool-parameters.mjs";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repoDir = path.resolve(siteDir, "..");
const generatedDir = path.join(siteDir, ".generated", "site");
const indexNames = ["full_text", "tags", "links", "context"];
const tutorials = ["installation", "quick_start", "quick_start_agent", "quick_start_context"];
const developerGuides = ["developers", "plugins/index", "plugins/manifest",
  "plugins/harness_connector", "plugins/domain_context_agent", "plugins/storage_backend", "plugins/job_step", "plugins/testing", "plugins/auto-finance"];
const maintenanceGuides = ["deployment", "backup", "troubleshooting"];
const contextGuides = ["connector", "context", "project_memory", "manage_agent", "reminder"];
const memoryGuides = ["file_system", "memory_files", "shell", "python", "memory_search"];
const technicalGuides = ["runtime", "memory_fs", "shell_engine", "python_engine", "indexes/overview", ...indexNames.map((name) => "indexes/" + name)];

test("generates every required bilingual guide", async () => {
  const names = [
    ...developerGuides.map((guide) => guide + ".md"),
    ...technicalGuides.map((guide) => guide + ".md"),
    "overview.md",
    "research.md",
    "performance.md",
    "configuration.md",
    "introduction.md",
    "architecture.md",
    "troubleshooting.md",
    "file_system.md",
    "shell.md",
    "python.md",
    "guide.md",
    "integration.md",
    "connector.md",
    "data_collection.md",
    "inbox_scheduling.md",
    "proactive.md",
    "context_agent.md",
    "memory.md",
    "context.md",
    "reminder.md",
    "deployment.md",
    "reference/skills.md",
    "prompts.md",
    "blog/index.md",
    "blog/reme5.md",
    "index.md",
    ...tutorials.map((guide) => guide + ".md"),
    "memory_search.md",
    "contributing.md",
    "reference/jobs.md",
  ];
  for (const language of ["zh", "en"]) {
    for (const name of names) await access(path.join(generatedDir, language, name));
  }
});

test("quick start headings match the sidebar and readers can opt into either session source", async () => {
  const defaults = parseYaml(await readFile(path.join(repoDir, "reme/builtin/config/default.yaml"), "utf8"));
  for (const name of ["watch_codex", "watch_claude"]) {
    assert.equal(defaults.jobs[name].backend, "cron");
  }
  for (const lang of ["zh", "en"]) {
    for (const slug of ["introduction", ...tutorials]) {
      const article = await readFile(path.join(generatedDir, lang, slug + ".md"), "utf8");
      assert.equal(article.split("\n")[0], "# " + messages[lang].pages[slug]);
      if (slug === "quick_start_context") {
        const starts = [...article.matchAll(/^```bash \[.+?\]\n([\s\S]*?)\n```$/gm)].map(match => match[1]);
        assert.equal(starts.length, 4);
        assert.deepEqual(starts.slice(0, 3), [
          "reme start jobs.watch_claude.enabled=false",
          "reme start jobs.watch_codex.enabled=false",
          "reme start",
        ]);
        assert.ok(starts[3].includes('components.connector.local_codex.root=/data/codex/sessions'));
        assert.ok(starts[3].includes('components.connector.local_claude.root=/data/claude/projects'));
        const [first, update] = article.split("{#check}");
        assert.match(first, /^reme list_context type=session limit=3$/m);
        assert.match(update, /^reme list_context type=session harness=codex session_id=mail-42$/m);
        assert.doesNotMatch(update, /type=session limit=3/);
      }
    }
  }
});

test("the introduction offers each tutorial before the overview diagram", async () => {
  for (const lang of ["zh", "en"]) {
    const page = await readFile(path.join(generatedDir, lang, "introduction.md"), "utf8");
    const diagram = page.indexOf("![");
    assert.ok(diagram > 0);
    const beforeDiagram = page.slice(0, diagram);
    const anchor = lang === "zh" ? "开始使用-reme" : "get-started-with-reme";
    assert.ok(beforeDiagram.includes(`id="${anchor}"`));
    for (const slug of tutorials) assert.ok(beforeDiagram.includes(`(./${slug}.md)`), `${lang}/${slug}`);
    assert.ok(page.includes("(./connector.md#history)"));
  }
});

test("the manual and execution pages keep distinct titles and existing anchors", async () => {
  for (const lang of ["zh", "en"]) {
    const read = slug => readFile(path.join(generatedDir, lang, slug + ".md"), "utf8");
    const { pages } = messages[lang];
    const guide = await read("guide");
    const cli = await read("integration");
    assert.equal(guide.split("\n")[0], "# " + pages.guide);
    for (const id of ["tasks", "choose"]) {
      assert.ok(guide.includes(`{#${id}}`));
      assert.ok(cli.includes(`id="${id}"`));
      assert.ok(cli.includes(`(./guide.md#${id})`));
    }
    for (const [tool, anchor] of [["shell", "linux-style-shell"], ["python", "python-codeact"]]) {
      const engine = tool + "_engine";
      const page = await read(engine);
      assert.notEqual(pages[tool], pages[engine]);
      assert.equal(page.split("\n")[0], "# " + pages[engine]);
      assert.ok(page.includes(`id="${anchor}"`));
    }
  }
});

test("README harness links match the setup guides and their installation commands", async () => {
  for (const lang of ["zh", "en"]) {
    const skill = lang === "zh" ? "reme-cli_zh" : "reme-cli";
    await access(path.join(repoDir, "reme/builtin/skills", skill, "SKILL.md"));
    const guide = await readFile(path.join(generatedDir, lang, "quick_start_agent.md"), "utf8");
    const overview = await readFile(path.join(generatedDir, lang, "overview.md"), "utf8");
    assert.ok(overview.includes(`(/${lang}/start/quick_start_agent#skill)`));
    const setup = guide.split("{#skill}")[1].split("{#verify}")[0];
    const tabs = [...setup.matchAll(/^```bash \[(.+?)\]\n([\s\S]*?)\n```$/gm)];
    const harnesses = ["Codex CLI", "Claude Code", "QwenPaw"];
    assert.deepEqual(tabs.map(([, name]) => name), harnesses);
    const rows = [...setup.matchAll(/^\| \[([^\]]+)\]\((https:\/\/[^)]+)\) \| .+$/gm)];
    assert.deepEqual(rows.map(([, name]) => name), harnesses);
    const table = overview.split("## 🔌 ")[1].split("\n## ")[0];
    const links = [...table.matchAll(/^\| ([^|]+?) \| \[[^\]]+\]\((https:\/\/[^)]+)\) \|$/gm)];
    assert.deepEqual(links.map(match => match.slice(1)), rows.map(match => match.slice(1)));
    for (const [, name, script] of tabs) {
      const [row] = rows.find(([, harness]) => harness === name);
      if (name === "QwenPaw") {
        assert.ok(row.includes(`https://qwenpaw.agentscope.io/docs/skills/?lang=${lang}`));
        assert.ok(script.includes(`qwenpaw skills install "$pkg/builtin/skills/${skill}" --agent-id "$agent_id"`));
        assert.ok(script.includes('qwenpaw skills list --agent-id "$agent_id" --status enabled'));
        continue;
      }
      const dest = script.match(/^dest=(\.[\w-]+\/skills\/reme-cli)$/m)?.[1];
      assert.ok(dest && row.includes(dest + "/SKILL.md"), name);
      assert.ok(script.includes(`cp -n "$pkg/builtin/skills/${skill}/SKILL.md" "$dest/SKILL.md"`));
      assert.ok(script.includes(`cmp "$dest/SKILL.md" "$pkg/builtin/skills/${skill}/SKILL.md"`));
    }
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

test("publishes finished developer guides in both languages", async () => {
  for (const lang of ["zh", "en"]) {
    for (const slug of [...developerGuides, "overview", "contributing"]) {
      const page = await readFile(path.join(generatedDir, lang, slug + ".md"), "utf8");
      assert.doesNotMatch(page, /写作大纲与参考代码|Outline and source code/i, lang + "/" + slug);
    }
  }
});

test("developer exercises keep live and offline finance configurations separate", async () => {
  for (const lang of ["zh", "en"]) {
    for (const slug of ["index", "manifest", "auto-finance"]) {
      const page = await readFile(path.join(generatedDir, lang, "plugins", slug + ".md"), "utf8");
      const config = [...page.matchAll(/^```yaml\n([\s\S]*?)^```/gm)]
        .map(match => parseYaml(match[1])).find(value => value.extends === "default");
      assert.equal(config.jobs.watch_codex.enabled, false);
      assert.equal(config.jobs.watch_claude.enabled, false);
      const live = slug === "auto-finance";
      assert.equal(config.jobs.run_auto_finance?.enabled ?? true, live);
      const filename = live ? "finance-live.yaml" : "finance-demo.yaml";
      assert.ok(page.includes(filename));
      if (!live) assert.ok(!page.includes("finance-live.yaml"));
    }
  }
});

test("publishes the root READMEs as localized project overviews", async () => {
  const english = await readFile(path.join(generatedDir, "en/overview.md"), "utf8");
  const chinese = await readFile(path.join(generatedDir, "zh/overview.md"), "utf8");
  assert.match(english, /^---\ntitle: ReMe Overview/m);
  assert.match(chinese, /^---\ntitle: ReMe 项目介绍/m);
  assert.match(english, /href="\/zh\/developers\/overview"/);
  assert.match(chinese, /href="\/en\/developers\/overview"/);
  for (const [language, overview] of [["en", english], ["zh", chinese]]) {
    // Shell comments inside fenced examples are not Markdown headings.
    const prose = overview.replace(/^```[^\n]*\n[\s\S]*?^```[ \t]*$/gm, "");
    assert.equal(prose.match(/^(?:# |<h1\b)/gm)?.length, 1);
    assert.match(overview, /<h1[^>]*>\s*<img src="\.\.\/figure\/reme_logo\.svg"/);
    const skill = language === "en" ? "reme-cli" : "reme-cli_zh";
    assert.ok(overview.includes(`(https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/${skill}/SKILL.md)`));
    const images = [...overview.matchAll(/<img [^>]*src="(\.\.\/figure\/[^"]+)"/g)];
    assert.ok(images.some(([, src]) => src !== "../figure/reme_logo.svg"), "the overview must include an illustration");
    for (const [, src] of images) await access(path.resolve(generatedDir, language, src));
    for (const page of ["memory_search", "context"]) {
      assert.ok(overview.includes(`(/${language}/guide/${page})`));
    }
  }
});

test("research guides distinguish historical results from current code in both languages", async () => {
  const guides = ["research", "performance", "papers/reme", "papers/expg", "papers/home",
    "benchmarks/longmemeval", "benchmarks/beam", "benchmarks/memlens", "benchmarks/mobilemem", "benchmarks/pibench"];
  for (const guide of guides) {
    const pages = await Promise.all(["zh", "en"].map(lang =>
      readFile(path.join(generatedDir, lang, guide + ".md"), "utf8")));
    for (const page of pages) {
      assert.doesNotMatch(page, /写作大纲|阅读大纲|Writing outline|Reading outline/i);
      if (guide.includes("/")) assert.match(page, /ReMe\/blob\/[a-f0-9]{40}\/.*\.(py|sh)/);
      if (guide.startsWith("papers/")) assert.ok(page.includes("[BibTeX]("));
      if (guide.startsWith("benchmarks/")) assert.ok(page.includes("../research.md#reproduce"));
    }
    const commands = pages.map(page => [...page.matchAll(/^```bash\n([\s\S]*?)^```/gm)].map(m => m[1]));
    assert.deepEqual(commands[0], commands[1], guide);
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
    "shell", "apply_patch", "view_image", "python", "upload", "download", "list_frontmatter", "update_frontmatter",
    "search", "list_tags", "traverse", "health_check", "help", "version",
    "manage_reminder", "list_context", "manage_agent",
  ];

  for (const language of ["zh", "en"]) {
    const reference = await readFile(path.join(generatedDir, language, "reference", "jobs.md"), "utf8");
    assert.doesNotMatch(reference, /read_inbox|watch_codex|run_auto_project|run_auto_dream/);
    assert.match(reference, /reme list_context type=session/);
    assert.match(reference, /reme manage_agent action=list_projects/);
    assert.match(reference, /reme manage_agent action=get_task agent_name=auto_memory/);
    assert.doesNotMatch(reference, /^reme manage_agent action=bind /m, "status examples must not change project bindings");
    assert.match(reference, /^reme help job=shell$/m);
    assert.doesNotMatch(reference, /^reme .*?(?: \.\.\.|=NOTICE_ID)$/m);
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
    const drafts = await readFile(path.join(generatedDir, language, "memory_files.md"), "utf8");
    const patch = reference.match(/^reme apply_patch <<'PATCH'\n[\s\S]+?^PATCH$/m)?.[0];
    assert.ok(patch && drafts.includes(patch), "patch works on the disposable draft");
    assert.ok(reference.includes('reme upload local_path="$(pwd -P)/plan.md"'));
    assert.ok(reference.includes('local_path="$(pwd -P)/copy.md"'));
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

test("links the launch article and the shipped Skills in both languages", async () => {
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
    const catalog = JSON.parse(await readFile(path.join(generatedDir, ".vitepress", "agents-" + lang + ".json"), "utf8"));
    assert.deepEqual(Object.keys(catalog.skills), ["reme-cli", "reme-fs-mcp", "reme-record"]);
    for (const name of Object.keys(catalog.skills)) {
      const file = path.join(repoDir, "reme/builtin/skills", name + (lang === "zh" ? "_zh" : ""), "SKILL.md");
      const raw = await readFile(file, "utf8");
      const skill = catalog.skills[name];
      assert.equal(skill.source, raw);
      assert.ok(skills.includes(raw));
      assert.deepEqual(skill.frontmatter, parseYaml(raw.split(/^---\r?$/m)[1]));
      assert.match(skill.html, /^<h1>/);
      assert.match(skill.html, /<pre\b/);
      assert.doesNotMatch(skill.html, /class="header-anchor"/);
    }
    const cli = catalog.skills["reme-cli"];
    const mcp = catalog.skills["reme-fs-mcp"];
    for (const name of catalog.agents.auto_memory.tools) assert.ok(mcp.source.includes("`" + name + "`"), name);
    assert.match(cli.html, /<table\b/);
    assert.match(cli.source, /^\+memory_tags: \[/m);
    for (const [name, tool] of Object.entries(catalog.tools)) {
      // CLI image responses contain encoded data; the Skill uses download and a native image viewer.
      assert.equal(cli.source.includes("reme " + name), tool.access !== "batch" && name !== "view_image", name);
    }
  }
});

test("each prompt panel renders and exports its own complete source", async () => {
  const variants = {
    read_inbox: ["harness", "message"], manage_reminder: ["recipient", "sender"],
  };
  for (const lang of ["zh", "en"]) {
    const file = path.join(generatedDir, ".vitepress", `agents-${lang}.json`);
    const { agents, tools } = JSON.parse(await readFile(file, "utf8"));
    const markdown = await readFile(path.join(generatedDir, lang, "prompts.md"), "utf8");
    for (const { panels } of [...Object.values(agents), ...Object.values(tools)]) {
      for (const { label, source, html } of Object.values(panels)) {
        assert.ok(markdown.includes(`### ${label}\n\n~~~~text\n${source}\n~~~~`));
        assert.doesNotMatch(html, /class="header-anchor"|data-flag=/);
      }
    }
    for (const agent of Object.values(agents)) {
      assert.deepEqual(Object.keys(agent.panels), ["query", "system"]);
      assert.ok(agent.panels.query.html.includes("{memory_dir}"));
      assert.match(agent.panels.system.html, /<h2>/);
    }
    for (const [name, { panels }] of Object.entries(tools)) {
      const flags = variants[name];
      const extra = name === "read_inbox" ? ["finance"] : [];
      const expected = flags ? [...flags, "template", ...extra] : ["description"];
      assert.deepEqual(Object.keys(panels), expected);
      for (const flag of flags ?? []) {
        const { source, html } = panels[flag];
        assert.equal(source, formatPrompt(panels.template.source, [flag]));
        assert.doesNotMatch(source + html, /\[(harness|message|recipient|sender)\]/);
        assert.match(html, /<p>/);
        assert.equal(html.match(/<[uo]l>/g)?.length, 1, "common and conditional items form one list");
      }
    }
    for (const name of ["shell", "python"]) {
      const { description } = tools[name].panels;
      assert.equal(tools[name].dynamic, false);
      assert.match(description.source, /tee --create-only|reme\.tee\(/);
      assert.match(description.html, /<pre\b/);
      assert.equal(description.html.match(/<[uo]l>/g)?.length, 1);
    }
    const { recipient, sender } = tools.manage_reminder.panels;
    assert.match(recipient.html, /<ol>/);
    assert.match(recipient.source, /mark_read/);
    assert.doesNotMatch(recipient.source, /include_read_hours/);
    assert.match(sender.source, /include_read_hours/);
    assert.doesNotMatch(sender.source, /mark_read/);
    assert.match(tools.read_inbox.panels.harness.source, /omitted_chars/);
    assert.doesNotMatch(tools.read_inbox.panels.message.source, /omitted_chars/);
    assert.match(tools.apply_patch.panels.description.html, /<pre\b/);
  }
});

test("the product demo uses the three bilingual tutorial results in order", async () => {
  const examples = JSON.parse(await readFile(path.join(generatedDir, ".vitepress/project-demo.json"), "utf8"));
  const [find, count, verify] = examples;
  assert.equal(examples.length, 3);
  for (const { command, parts } of examples) {
    assert.equal(parts.map(part => part.content).join(""), command);
    assert.ok(parts.some(part => part.color));
    assert.ok(command.split("\n").every(line => line.length <= 33), "keep the demo readable on narrow screens");
  }
  assert.match(find.command, /^reme shell <<'SH'\n/);
  assert.ok(find.command.includes("grep -n") && find.command.includes("| sort"));
  assert.deepEqual(find.output.split("\n"), [
    "mon.md:2:TODO trace message 42",
    "tue.md:2:TODO trace message 42",
    "tue.md:3:TODO test retry with the same message ID",
  ]);
  assert.match(count.command, /^reme python <<'PY'\n/);
  assert.ok(count.command.includes('reme.grep("^TODO ", p)'));
  assert.ok(count.command.includes("for row in hits.splitlines():"));
  assert.ok(count.command.includes("tasks.add(row.strip())"));
  assert.equal(count.output, "2");
  assert.ok(count.command.includes("remefs://project/mailer"));
  assert.match(verify.command, /^reme shell <<'SH'\n/);
  assert.ok(verify.command.includes("for note in") && verify.command.includes("head -n 1"));
  assert.deepEqual(verify.output.split("\n"), [
    "Mail 42 arrived twice after a timeout.",
    "The server accepted mail 42 before the client timed out.",
  ]);
});

test("the Local command is visible and alternative storage and model examples match across languages", async () => {
  for (const [guide, labels] of [
    ["installation", ["SQLite", "SSH", "SFTP"]],
    ["quick_start_context", ["Codex", "AgentScope", "Claude Code"]],
  ]) {
    const tabs = async (lang) => {
      const page = await readFile(path.join(generatedDir, lang, guide + ".md"), "utf8");
      if (guide === "installation") {
        const start = page.split("{#start}")[1].split("{#verify}")[0];
        const [visible, other] = start.split(":::: details");
        assert.match(visible, /^```bash \[Local\]\nreme start config=file_system workspace_dir=\.reme-shell-demo\/mailer$/m);
        assert.ok(other.includes("::: code-group") && other.includes("[SFTP]"));
      }
      const group = page.split("::: code-group")[1].split(":::")[0];
      return [...group.matchAll(/^```(?:bash|ini) \[(.+?)\]\n([\s\S]*?)\n```$/gm)].map(m => m.slice(1));
    };
    const zh = await tabs("zh");
    assert.deepEqual(zh.map(([label]) => label), labels);
    assert.deepEqual(await tabs("en"), zh);
  }
});

test("the memory tutorial saves a project decision and a second client can trace it to the note", async () => {
  const query = "reme list_context type=project project_name=mailer";
  for (const lang of ["zh", "en"]) {
    const read = slug => readFile(path.join(generatedDir, lang, slug + ".md"), "utf8");
    const summary = (await read("quick_start")).split("{#summary}")[1];
    const parts = summary.split(query);
    assert.equal(parts.length, 3);
    assert.ok(parts[1].includes('tee --create-only "$dir/SUMMARY.md"'));
    const item = JSON.parse(parts[2].match(/^```json\n([\s\S]*?)\n```$/m)[1]);
    assert.equal(item.project_name, "mailer");
    assert.equal(item.path, "remefs://project/mailer");
    assert.ok(parts[1].includes(`echo '${item.summary}'`));
    assert.ok(item.summary.includes("(tue.md)"));
    const handoff = (await read("quick_start_agent")).split("{#handoff}")[1];
    assert.ok(handoff.includes(query) && handoff.includes(`${item.path}/tue.md`));
  }
});

test("tutorials, technical guides and README demos have matching bilingual examples", async () => {
  async function examples(lang, guide) {
    const page = await readFile(path.join(generatedDir, lang, guide + ".md"), "utf8");
    return [...page.matchAll(/^```(?:bash|yaml|python|toml|ini|text|jsonl)\n([\s\S]*?)\n```$/gm)].map((match) => match[1]);
  }
  for (const guide of [...tutorials, ...technicalGuides, ...memoryGuides, ...contextGuides, ...maintenanceGuides, ...developerGuides, "inbox_scheduling", "proactive"]) {
    const blocks = await examples("zh", guide);
    assert.ok(blocks.length, guide);
    assert.deepEqual(await examples("en", guide), blocks, guide);
  }
  const demo = async (lang) => (await examples(lang, "overview")).map((block) =>
    block.replace(/^# .+$/gm, "")
  );
  assert.deepEqual(await demo("en"), await demo("zh"));
});

test("each index has its own illustration and a link from the search guide", async () => {
  for (const lang of ["zh", "en"]) {
    const search = await readFile(path.join(generatedDir, lang, "memory_search.md"), "utf8");
    for (const name of indexNames) {
      const article = await readFile(path.join(generatedDir, lang, "indexes", name + ".md"), "utf8");
      assert.ok(search.includes(`(./indexes/${name}.md)`), `${lang} search should link to ${name}`);
      assert.ok(article.includes(`(../../figure/reme5/${name}.svg)`), `${lang} ${name} needs its own diagram`);
    }
  }
});

test("all technical diagrams use the shared source, accessible labels and adaptive colors", async () => {
  const pages = ["overview", "file_system", "blog/reme5", ...technicalGuides, ...developerGuides];
  const documents = {};
  for (const lang of ["zh", "en"]) {
    const files = pages.map((page) => readFile(path.join(generatedDir, lang, page + ".md"), "utf8"));
    documents[lang] = (await Promise.all(files)).join("\n");
  }
  assert.equal(figures.size, 18);
  for (const [name, source] of figures) {
    const file = "figure/" + name;
    const svg = await readFile(path.join(generatedDir, file), "utf8");
    assert.equal(svg, source, `Run npm run figures to refresh ${file}`);
    if (name === "reme-overview-animated.svg") {
      assert.match(svg, /viewBox="0 0 1152 480"/);
      for (const action of ["list_context", "shell", "python"]) {
        assert.ok(svg.includes(`>reme ${action}</text>`), `Missing CLI label for ${action}`);
      }
    } else {
      assert.match(svg, /viewBox="0 0 960 \d+"/);
    }
    assert.match(svg, /role="img" aria-labelledby="title desc"/);
    assert.match(svg, /<title id="title">[^<]+<\/title>/);
    assert.match(svg, /<desc id="desc">[^<]+<\/desc>/);
    assert.match(svg, /prefers-color-scheme:\s*dark/);
    assert.match(svg, /prefers-reduced-motion:\s*no-preference/);
    assert.doesNotMatch(svg, /<rect [^>]*width="100%"/);
    assert.doesNotMatch(svg, /<(script|foreignObject|image)\b/);
    for (const [lang, content] of Object.entries(documents)) {
      assert.ok(content.includes(file), `${lang} should use ${file}`);
    }
  }
});

test("both launch articles retain their nine illustrations", async () => {
  for (const lang of ["zh", "en"]) {
    const post = await readFile(path.join(generatedDir, lang, "blog/reme5.md"), "utf8");
    for (const name of ["cover", "files", "hub", "index", "layers", "pipeline", "plugins", "reminders", "scopes"]) {
      const file = `figure/reme5/${name}.svg`;
      assert.ok(post.includes(file), `${lang} article should use ${file}`);
    }
  }
});

test("Job tables explain alternatives and required arguments for each action", async () => {
  for (const lang of ["zh", "en"]) {
    const reference = await readFile(path.join(generatedDir, lang, "reference/jobs.md"), "utf8");
    assert.ok(reference.includes("| `execution_timeout` | `number or null` |"));
    assert.ok(reference.includes("| `notice_id` | `string` | `mark_read` |"));
    assert.ok(!reference.includes("| `include_read_hours` |"));
    assert.ok(reference.includes("| `action` | `list / mark_read` |"));
    assert.ok(reference.includes("| `task` | `string` | `update_task` |"));
    assert.match(reference, /\| `query` \| `string` \| (one of|任选其一) \|/);
  }
});

test("prompt templates keep matching flags and localize nested parameter descriptions", () => {
  const template = "Reminder\n[recipient] read\n[sender] send\n{path}";
  assert.equal(formatPrompt(template, ["recipient"]), "Reminder\nread\n{path}");
  assert.equal(formatPrompt(template, ["sender"]), "Reminder\nsend\n{path}");
  const field = { type: "string", description: "Path", description_zh: "路径", description_xx: "Custom path" };
  const literal = { description_xx: "data" };
  const schema = { anyOf: [{ type: "array", items: field }], additionalProperties: false,
    $defs: { description_xx: field }, examples: [literal] };
  for (const [lang, description] of [["zh", "路径"], ["XX_test", "Custom path"], ["en", "Path"]]) {
    const result = localizedParameters(schema, lang);
    assert.deepEqual(result.anyOf[0].items, { type: "string", description });
    assert.deepEqual(result.$defs.description_xx, { type: "string", description });
    assert.deepEqual(result.examples, [literal]);
    assert.equal(result.additionalProperties, false);
  }
});

test("the tool sidebar shares Job API groups and includes each available tool once", async () => {
  for (const lang of ["zh", "en"]) {
    const { tools, toolGroups } = JSON.parse(await readFile(path.join(generatedDir, ".vitepress", `agents-${lang}.json`), "utf8"));
    const jobs = await readFile(path.join(generatedDir, lang, "reference/jobs.md"), "utf8");
    assert.deepEqual(toolGroups.flatMap(group => group.names).sort(), Object.keys(tools).sort());
    assert.deepEqual(toolGroups.map(group => group.id), ["files", "retrieval", "agent", "system"]);
    assert.deepEqual(toolGroups.map(group => group.text), lang === "zh"
      ? ["文件操作", "索引", "管理", "系统"]
      : ["Files", "Index", "Management", "System"]);
    assert.deepEqual(toolGroups.filter(group => group.expanded), [toolGroups[0]]);
    assert.ok(toolGroups[2].names.includes("read_inbox"));
    assert.ok(!jobs.includes("### `read_inbox`"));
    for (const { text, names } of toolGroups) {
      const section = jobs.split(`\n## ${text}\n`)[1].split("\n## ")[0];
      const published = names.filter(name => tools[name].access !== "batch");
      assert.deepEqual([...section.matchAll(/^### `([^`]+)`/gm)].map(match => match[1]), published);
    }
  }
});

test("a subclass can replace a localized role independently of its task", () => {
  const base = { system_prompt: "Default", system_prompt_zh: "默认" };
  const topic = { system_prompt: "Topic", task: "Review" };
  const child = { task: "Check", system_prompt_zh: "子类" };
  assert.equal(inheritedPrompt([child, topic, base], "system_prompt", "zh-CN"), "子类");
  assert.equal(inheritedPrompt([child, topic, base], "system_prompt", "en"), "Topic");
  assert.equal(inheritedPrompt([topic, base], "system_prompt", "zh"), "Topic");
  assert.equal(inheritedPrompt([child, topic, base], "task", "zh"), "Check");
});

test("the prompt explorer assembles each localized agent and includes its tools inline", async () => {
  const yaml = async file => parseYaml(await readFile(path.join(repoDir, file), "utf8"));
  const defaults = await yaml("reme/builtin/config/default.yaml");
  const files = await yaml("reme/builtin/config/file_system.yaml");
  const manage = await yaml("reme/steps/context_agent/manage.yaml");
  const simple = [
    "list_context", "manage_agent", "help", "version", "health_check", "upload", "download",
    "shell", "python", "apply_patch", "view_image", "list_frontmatter", "update_frontmatter", "list_tags", "search", "traverse",
  ];
  const steps = {
    read_inbox: "inbox/read_inbox", manage_reminder: "inbox/manage_reminder",
  };
  const plugin = await yaml("plugins/auto-finance/src/reme_auto_finance/plugin.yaml");
  const configs = { ...defaults.components.context_agent, ...plugin.application_defaults.components.context_agent };
  const system = await yaml("reme/components/agent/agent_wrapper/base.yaml");
  const context = await yaml("reme/components/context_agent/base.yaml");
  const finance = await yaml("plugins/auto-finance/src/reme_auto_finance/agent.yaml");
  for (const lang of ["zh", "en"]) {
    const suffix = lang === "zh" ? "_zh" : "";
    const data = JSON.parse(await readFile(path.join(generatedDir, ".vitepress", `agents-${lang}.json`), "utf8"));
    assert.deepEqual(Object.keys(data.agents), Object.keys(configs));
    assert.deepEqual(Object.keys(data.tools).sort(), [...simple, ...Object.keys(steps)].sort());
    for (const name of simple) {
      const tool = data.tools[name];
      const job = files.jobs[name] ?? defaults.jobs[name];
      assert.equal(tool.dynamic, false);
      assert.equal(tool.panels.description.source, job["description" + suffix]);
      assert.ok(tool.parameters.properties);
      assert.ok(!("yaml" in tool));
      assert.equal(tool.access, ["upload", "download"].includes(name) ? "local" : "public");
    }
    assert.deepEqual(data.tools.manage_agent.parameters, localizedParameters(manage.manage_agent_parameters, lang));
    for (const name of ["upload", "download"]) {
      const { required, properties } = data.tools[name].parameters;
      assert.deepEqual(required, ["local_path", "remefs_path"]);
      assert.equal(properties.local_path.minLength, 1);
      assert.match(properties.local_path.description, lang === "zh" ? /绝对路径/ : /Absolute/);
      assert.equal(properties.remefs_path.pattern, "^remefs://");
      assert.equal(properties.overwrite.default, false);
    }
    const fields = data.tools.update_frontmatter.parameters.properties;
    assert.equal(fields.key.enum, undefined);
    assert.equal(fields.key.description, files.jobs.update_frontmatter.parameters.properties.key["description" + suffix]);
    assert.deepEqual(fields.value.anyOf.map(option => option.type), ["array", "string", "number", "boolean", "object", "null"]);
    assert.equal(data.tools.read_inbox.access, "batch");
    const reference = await readFile(path.join(generatedDir, lang, "reference/jobs.md"), "utf8");
    assert.doesNotMatch(reference, /\[(batch|default|recipient|sender)\]|\{tag_key\}|\{directory\}/);
    for (const [name, tool] of Object.entries(data.tools)) {
      if (!tool.parameters.properties?.action) continue;
      const description = (tool.panels.template ?? tool.panels.description).source;
      for (const [, sample] of description.matchAll(/`(\{[^`\n]*\})`/g)) {
        assert.ok(Object.hasOwn(JSON.parse(sample), "action"), name + " " + sample);
      }
    }
    const reminder = data.tools.manage_reminder.panels.template.source;
    assert.ok(reminder.lastIndexOf("[recipient]") < reminder.indexOf("[sender]"));
    for (const tag of ["recipient", "sender"]) {
      const lines = reminder.split("\n").filter(line => line.startsWith("[" + tag + "] "));
      assert.ok(lines.length > 0);
      for (const line of lines) assert.equal(reference.includes(line.slice(tag.length + 3)), tag === "recipient");
    }
    for (const [name, syntax, delimiter] of [["shell", "sh", "SH"], ["python", "python", "PY"]]) {
      const description = data.tools[name].panels.description.source;
      assert.doesNotMatch(description, /^\[\w+\]|\{directory\}/m);
      const script = description.split("```" + syntax + "\n")[1].split("\n```")[0];
      assert.ok(reference.includes(script));
      const guide = await readFile(path.join(generatedDir, lang, name + ".md"), "utf8");
      assert.ok(guide.includes(`reme ${name} <<'${delimiter}'\n${script}\n${delimiter}`));
    }
    const patchDescription = data.tools.apply_patch.panels.description.source;
    const patch = patchDescription.split("```text\n")[1].split("\n```")[0];
    const filesGuide = await readFile(path.join(generatedDir, lang, "memory_files.md"), "utf8");
    assert.ok(reference.includes(patchDescription));
    assert.equal(reference.match(/^- `\*\*\* (?:Update File|Add File|Move to|Delete File): URI`/gm)?.length, 4);
    const practicePatch = patch.replaceAll("project/mailer/", "project/mail-patch/");
    assert.ok(filesGuide.includes("reme apply_patch <<'PATCH'\n" + practicePatch + "\nPATCH"));
    assert.doesNotMatch(filesGuide, /^\*\*\* .*: remefs:\/\/project\/mailer\//m, "leave the quick start notes intact");
    assert.ok(reference.includes(data.tools.manage_agent.panels.description.source));
    for (const name of ["shell", "python", "view_image", "list_context", "manage_agent", "list_frontmatter", "update_frontmatter"]) {
      const section = reference.split("### `" + name + "`")[1].split("\n##")[0];
      const { description } = data.tools[name].panels;
      const samples = [...description.source.matchAll(/`(\{[^`\n]*\})`/g)];
      assert.ok(samples.length > 0, name);
      for (const [, sample] of samples) {
        assert.ok(section.includes("`" + sample + "`"), sample);
      }
    }
    for (const [name, config] of Object.entries(configs)) {
      const agent = data.agents[name];
      assert.deepEqual(agent.skills, config.skills);
      assert.deepEqual(agent.tools, config.job_tools);
      for (const job of agent.tools) {
        const definition = data.tools[job];
        if (steps[job]) {
          const step = await yaml("reme/steps/" + steps[job] + ".yaml");
          assert.equal(definition.panels.template.source, step[job + "_description" + suffix]);
          assert.equal(definition.dynamic, true);
        }
        assert.ok(definition.parameters.properties);
        assert.doesNotMatch(JSON.stringify(definition.parameters), /"description_zh":/);
        assert.ok(!("yaml" in definition));
      }
      const source = name === "auto-finance" ? finance : await yaml(`reme/components/context_agent/${config.backend}.yaml`);
      const { query, system: role } = agent.panels;
      assert.equal(query.source, source["task" + suffix] ?? source.task);
      assert.ok(query.source.includes("{memory_dir}"));
      assert.ok(agent.target.endsWith("/SUMMARY.md"));
      assert.ok(!query.source.includes("`read_inbox`"));
      assert.ok(role.source.includes("`read_inbox`"));
      assert.doesNotMatch(role.source, /reme_read_inbox|mcp__reme__/);
      assert.ok(!role.source.includes(system["base_system_prompt" + suffix]));
      const entries = agent.skills.map(key => {
        const { source, frontmatter } = data.skills[key];
        assert.ok(!role.source.includes(source.split(/^---\r?$/m)[2].trim()));
        return `- name: ${key}\n  description: ${frontmatter.description}\n  path: remefs://skills/builtin/${key}/SKILL.md`;
      });
      const base = context["system_prompt" + suffix];
      assert.equal(role.source, [base, system["skill_instructions" + suffix], ...entries].join("\n\n"));
    }
    const { message, finance: pluginInput } = data.tools.read_inbox.panels;
    assert.equal(pluginInput.source, message.source + "\n\n" + finance["input_description" + suffix]);
    const generation = files.jobs.shell.parameters.properties.expected_generation;
    assert.equal(data.tools.shell.parameters.properties.expected_generation.description,
      generation["description" + suffix]);
  }
});

test("tool parameter views preserve types, defaults, nested fields and action rules", async () => {
  const { tools } = JSON.parse(await readFile(path.join(generatedDir, ".vitepress/agents-zh.json"), "utf8"));
  const rows = (name, mode) => parameterRows(tools[name].parameters, messages.zh, mode);
  const field = (tool, name, mode) => rows(tool, mode).find(row => row.name === name);
  assert.equal(field("shell", "cmd").status, "required");
  assert.deepEqual(field("shell", "execution_timeout").types, ["number", "null"]);
  assert.equal(field("shell", "execution_timeout").defaultText, "null");
  assert.equal(field("upload", "overwrite").defaultText, "false");
  assert.equal(field("search", "tags").defaultText, "[]");
  assert.deepEqual(field("traverse", "path").types, ["string", "string[]"]);
  assert.deepEqual(rows("read_inbox"), []);

  assert.equal(parameterMode(tools.manage_reminder.parameters), "action");
  assert.equal(rows("manage_reminder").length, 6);
  assert.equal(field("manage_reminder", "action").defaultText, '"list"');
  assert.equal(field("manage_reminder", "action", "list").status, "optional");
  assert.equal(field("manage_reminder", "action", "add").status, "required");
  for (const name of ["priority", "content"]) {
    assert.equal(field("manage_reminder", name).status, "conditional");
    assert.equal(field("manage_reminder", name, "add").status, "required");
    assert.equal(field("manage_reminder", name, "list").status, "excluded");
  }
  assert.deepEqual(field("manage_reminder", "priority").values, ["P0", "P1", "P2"]);
  assert.equal(field("manage_reminder", "notice_id", "cancel").status, "required");
  assert.equal(field("manage_reminder", "include_read_hours", "list").status, "optional");
  for (const name of ["notice_id", "status", "include_read_hours"]) {
    assert.equal(field("manage_reminder", name, "add").status, "excluded");
  }
  for (const action of ["mark_read", "cancel"]) {
    assert.equal(field("manage_reminder", "status", action).status, "excluded");
    assert.equal(field("manage_reminder", "include_read_hours", action).status, "excluded");
  }
  assert.equal(field("manage_agent", "task", "list").status, "excluded");
  assert.equal(field("manage_agent", "task", "update_task").status, "required");
  assert.equal(parameterMode(tools.manage_agent.parameters), "action");
  assert.equal(field("manage_agent", "action").defaultText, '"list"');
  assert.equal(field("manage_agent", "agent_name", "reset_task").status, "exclusive");
  assert.equal(field("manage_agent", "project_name", "get_task").status, "exclusive");
  assert.equal(field("manage_agent", "agent_name", "enable").status, "required");
  assert.equal(field("manage_agent", "project_name", "list_projects").status, "optional");
  assert.equal(field("manage_agent", "agent_name", "bind").status, "excluded");
  assert.equal(field("manage_agent", "paths", "unbind").status, "required");
  assert.equal(alternatives(tools.search.parameters, messages.zh).length, 2);
  assert.match(field("search", "page").hints[0], /query.*不可用/);
  assert.match(field("list_context", "type").hints[0], /harness.*session_id.*group_by.*session/);
});

test("the README demonstrates shell redirection and the memory tutorial preserves existing notes", async () => {
  for (const lang of ["en", "zh"]) {
    const read = slug => readFile(path.join(generatedDir, lang, slug + ".md"), "utf8");
    const [overview, tutorial, installation, agent] = await Promise.all(
      ["overview", "quick_start", "installation", "quick_start_agent"].map(read)
    );
    const start = "reme start config=file_system workspace_dir=.reme-shell-demo/mailer";
    assert.match(overview, /^```bash\nreme start$/m);
    for (const article of [installation, agent]) assert.ok(article.includes(start));
    const firstShell = (page) => page.match(/^reme shell <<'SH'\n[\s\S]+?^SH$/m)[0];
    const demo = firstShell(overview);
    const setup = firstShell(tutorial);
    const home = JSON.parse(await readFile(path.join(generatedDir, ".vitepress/project-setup.json"), "utf8"));
    assert.deepEqual(home, { start, notes: setup });
    for (const day of ["mon", "tue"]) assert.ok(setup.includes(`tee --create-only "$dir/${day}.md"`));
    assert.doesNotMatch(setup, />/);
    const sessionDir = "remefs://session/demo/mail-42";
    assert.ok(demo.includes(`dir=${sessionDir}`));
    assert.ok(demo.includes('if [ ! -d "$dir" ]; then'));
    assert.ok(demo.includes(`echo 'TODO trace mail 42' | tee "$dir/mon.md" > "$dir/tue.md"`));
    assert.ok(demo.includes(`echo 'TODO test retries' >> "$dir/tue.md"`));
    assert.ok(overview.includes(`root = "${sessionDir}"`));
    assert.ok(overview.includes('reme.cat(f"{root}/mon.md", f"{root}/tue.md")'));
    assert.ok(overview.includes("sorted(set(notes.splitlines()))"));
    assert.ok(overview.includes('reme.tee("--create-only", f"{root}/SUMMARY.md", stdin=summary)'));
    assert.deepEqual(overview.match(/^reme list_context\b.*$/gm), ["reme list_context"]);
    const sessions = JSON.parse(overview.match(/^```json\n([\s\S]+?)\n```$/m)[1]);
    assert.deepEqual(sessions, [{
      harness: "demo",
      session_id: "mail-42",
      path: sessionDir,
      summary: "- TODO test retries\n- TODO trace mail 42",
    }]);
    const [find] = JSON.parse(await readFile(path.join(generatedDir, ".vitepress/project-demo.json"), "utf8"));
    assert.ok(tutorial.includes(find.command));
    assert.ok(tutorial.includes(find.output));
  }
});
