import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { parse as parseYaml } from "yaml";
import { figures } from "../scripts/figures.mjs";
import { formatPrompt, inheritedPrompt } from "../scripts/agent-reference.mjs";
import { sections } from "../../docs/.vitepress/routes.mjs";
import { messages } from "../../docs/.vitepress/i18n/index.mjs";
import { alternatives, parameterMode, parameterRows } from "../../docs/.vitepress/theme/tool-parameters.mjs";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repoDir = path.resolve(siteDir, "..");
const generatedDir = path.join(siteDir, ".generated", "site");
const indexNames = ["full_text", "tags", "links", "context"];
const tutorials = ["installation", ...sections.start.handsOn];
const developerGuides = Object.values(sections.developers).flat()
  .filter(slug => !sections.developers.openSource.includes(slug))
  .map(slug => slug.replace(/\/$/, "/index"));
const technicalGuides = ["runtime", ...sections.principles.memoryInfrastructure, ...sections.principles.indexes];

test("quick start headings match the sidebar and readers can opt into either session source", async () => {
  const { defaults } = parseYaml(await readFile(path.join(repoDir, "reme/plugins/connector_harness/plugin.yaml"), "utf8"));
  for (const name of ["watch_codex", "watch_claude"]) {
    assert.equal(defaults.jobs[name].expose, false);
    assert.equal(defaults.schedules[name].job, name);
  }
  for (const lang of ["zh", "en"]) {
    for (const slug of ["introduction", ...tutorials]) {
      const article = await readFile(path.join(generatedDir, lang, slug + ".md"), "utf8");
      assert.equal(article.split("\n")[0], "# " + messages[lang].pages[slug]);
      if (slug === "quick_start_context") {
        const starts = [...article.matchAll(/^```bash \[.+?\]\n([\s\S]*?)\n```$/gm)].map(match => match[1]);
        assert.equal(starts.length, 4);
        assert.deepEqual(starts.slice(0, 3), [
          "reme start jobs.connector-harness.watch_claude.enabled=false",
          "reme start jobs.connector-harness.watch_codex.enabled=false",
          "reme start",
        ]);
        assert.ok(starts[3].includes('components.connector.connector-harness.local_codex.settings.root=/data/codex/sessions'));
        assert.ok(starts[3].includes('components.connector.connector-harness.local_claude.settings.root=/data/claude/projects'));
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

test("README skill locations and links match the setup guides and their installation commands", async () => {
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
    const overviewRows = [...table.matchAll(/^\| ([^|]+?) \| [^|]+ \| \[[^\]]+\]\((https:\/\/[^)]+)\) \|$/gm)];
    const setupDetails = ([line, name, url]) => [name, url, line.match(/`([^`]+)`/)?.[1]];
    assert.deepEqual(overviewRows.map(setupDetails), rows.map(setupDetails));
    for (const [, name, script] of tabs) {
      const [row] = rows.find(([, harness]) => harness === name);
      if (name === "QwenPaw") {
        assert.ok(row.includes(`https://qwenpaw.agentscope.io/docs/skills/?lang=${lang}`));
        assert.ok(row.includes("`qwenpaw skills install`"));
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

test("developer exercises keep live and offline finance configurations separate", async () => {
  for (const lang of ["zh", "en"]) {
    for (const slug of ["index", "manifest", "auto-finance"]) {
      const page = await readFile(path.join(generatedDir, lang, "plugins", slug + ".md"), "utf8");
      const config = [...page.matchAll(/^```yaml\n([\s\S]*?)^```/gm)]
        .map(match => parseYaml(match[1])).find(value => value.plugins?.includes("auto-finance"));
      assert.deepEqual(config.plugins, ["auto-finance"]);
      assert.equal(config.extends, undefined);
      const live = slug === "auto-finance";
      assert.equal(config.jobs?.["auto-finance.run_auto_finance"]?.enabled ?? true, live);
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
      assert.match(text, /^reme shell\b/m);
      assert.match(text, /\breme apply_patch\b/);
    }
  }
});

test("generates only callable Jobs from the default and file system presets", async () => {
  const files = parseYaml(await readFile(path.join(repoDir, "reme/builtin/config/file_system.yaml"), "utf8"));
  const config = parseYaml(await readFile(path.join(repoDir, "reme/builtin/config/default.yaml"), "utf8"));
  assert.deepEqual(files.plugins, ["file-system"]);
  assert.deepEqual(config.plugins, ["file-system", "auto-memory", "auto-dream", "auto-project"]);
  const fileJobs = parseYaml(await readFile(path.join(repoDir, "reme/plugins/file_system/plugin.yaml"), "utf8")).defaults.jobs;
  const builtinJobs = parseYaml(await readFile(path.join(repoDir, "reme/app/builtin/config/default.yaml"), "utf8")).jobs;
  const callableJobs = [
    "shell", "apply_patch", "view_image", "python", "upload", "download", "list_frontmatter", "update_frontmatter",
    "search", "list_tags", "traverse", "health_check", "help", "version",
    "reminder_inbox", "list_context", "manage_agent", "manage_project",
  ];

  for (const language of ["zh", "en"]) {
    const reference = await readFile(path.join(generatedDir, language, "reference", "jobs.md"), "utf8");
    assert.doesNotMatch(reference, /read_inbox|watch_codex|run_auto_project|run_auto_dream/);
    assert.match(reference, /reme list_context type=session/);
    assert.match(reference, /reme manage_project action=list/);
    assert.match(reference, /reme manage_agent action=get_task agent_name=auto_memory/);
    assert.doesNotMatch(reference, /^reme manage_project action=bind /m, "status examples must not change project bindings");
    assert.match(reference, /^reme help name=shell$/m);
    assert.doesNotMatch(reference, /^reme .*?(?: \.\.\.|=NOTICE_ID)$/m);
    const headings = [...reference.matchAll(/^### `([a-z_]+)`$/gm)].map(([, name]) => name);
    assert.deepEqual(headings.sort(), [...callableJobs].sort());
    for (const name of callableJobs) {
      const section = reference.split("### `" + name + "`")[1].split("\n##")[0];
      assert.ok(section.includes("reme " + name), name);
      assert.equal(section.includes("file_system · default"), name in fileJobs || name in builtinJobs, name);
      if (name === "upload" || name === "download") {
        assert.match(section, /\| `local_path` \| `string` \| (yes|是) \|/);
        assert.match(section, /integration.md#file-transfers/);
        assert.doesNotMatch(section, /data_base64/);
      }
      const mcp = section.indexOf("MCP · `" + name + "`");
      assert.equal(mcp >= 0, !["upload", "download"].includes(name), name);
      if (mcp >= 0) assert.ok(section.indexOf("reme " + name) < mcp, name);
    }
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
    const skills = await page("prompts/skills");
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
    shell: ["writable", "readonly"], python: ["writable", "readonly"],
    read_inbox: ["harness", "message"],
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
        const active = name === "shell" ? [flag, "python"] : [flag];
        assert.equal(source, formatPrompt(panels.template.source, active));
        assert.doesNotMatch(source + html, /\[(harness|message|recipient|sender|writable|readonly)\]/);
        assert.match(html, /<p>/);
        assert.equal(html.match(/<[uo]l>/g)?.length, 1, "common and conditional items form one list");
      }
    }
    for (const name of ["shell", "python"]) {
      const { writable, readonly } = tools[name].panels;
      assert.equal(tools[name].dynamic, true);
      assert.match(writable.source, /set -C|reme\.tee\(/);
      assert.doesNotMatch(readonly.source, /set -C|reme\.tee\(/);
      for (const panel of [writable, readonly]) {
        assert.match(panel.html, /<pre\b/);
        assert.doesNotMatch(panel.source, /\[python\]/);
        if (name === "shell") assert.match(panel.source, /python3 -/);
      }
    }
    const recipient = tools.reminder_inbox.panels.description;
    const sender = tools.reminder_outbox.panels.description;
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

test("storage and model examples match across languages", async () => {
  for (const [guide, labels] of [
    ["installation", ["SQLite", "SSH", "SFTP"]],
    ["quick_start_context", ["Codex", "AgentScope", "Claude Code"]],
  ]) {
    const tabs = async (lang) => {
      const page = await readFile(path.join(generatedDir, lang, guide + ".md"), "utf8");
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
    assert.ok(parts[1].includes('set -C && echo '));
    assert.ok(parts[1].includes('> "$dir/SUMMARY.md"'));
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
  const { files, context, operations } = sections.guide;
  const guides = [
    ...tutorials, ...technicalGuides, ...files, ...context, ...operations, ...developerGuides,
    ...sections.developers.openSource, "integration", "inbox_scheduling", "proactive",
  ];
  for (const guide of guides) {
    const blocks = await examples("zh", guide);
    assert.ok(blocks.length, guide);
    assert.deepEqual(await examples("en", guide), blocks, guide);
  }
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

test("prompt templates select only the flags enabled for a batch", () => {
  const template = "Input\n[harness] citation\n[message] event\n{path}";
  assert.equal(formatPrompt(template, ["harness"]), "Input\ncitation\n{path}");
  assert.equal(formatPrompt(template, ["message"]), "Input\nevent\n{path}");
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
  const manifests = await Promise.all(["file_system", "context_agent", "auto_memory", "auto_dream", "auto_project"]
    .map(name => yaml("reme/plugins/" + name + "/plugin.yaml")));
  const builtin = await yaml("reme/app/builtin/config/default.yaml");
  const jobs = Object.assign({}, builtin.jobs, ...manifests.map(entry => entry.defaults.jobs));
  const simple = [
    "list_context", "manage_agent", "manage_project", "reminder_inbox", "reminder_outbox", "help", "version", "health_check", "upload", "download",
    "apply_patch", "view_image", "list_frontmatter", "update_frontmatter", "list_tags", "search", "traverse",
  ];
  const steps = {
    shell: "file_system/steps/execution", python: "file_system/steps/execution",
    read_inbox: "context_agent/steps/read_inbox",
  };
  const plugin = await yaml("plugins/auto-finance/src/reme_auto_finance/plugin.yaml");
  const configs = {};
  for (const entry of [...manifests, plugin]) {
    for (const [name, { backend, settings }] of Object.entries(entry.defaults.components.context_agent ?? {})) {
      configs[name] = { backend, ...settings };
    }
  }
  const system = await yaml("reme/plugins/context_agent/components/agent_wrapper/base.yaml");
  const context = await yaml("reme/plugins/context_agent/components/agent/base.yaml");
  const finance = await yaml("plugins/auto-finance/src/reme_auto_finance/components/agent.yaml");
  for (const lang of ["zh", "en"]) {
    const suffix = lang === "zh" ? "_zh" : "";
    const data = JSON.parse(await readFile(path.join(generatedDir, ".vitepress", `agents-${lang}.json`), "utf8"));
    assert.deepEqual(Object.keys(data.agents), Object.keys(configs));
    assert.deepEqual(Object.keys(data.tools).sort(), [...simple, ...Object.keys(steps)].sort());
    for (const name of simple) {
      const tool = data.tools[name];
      const job = jobs[name];
      assert.equal(tool.dynamic, false);
      assert.equal(tool.panels.description.source, job["description" + suffix] ?? job.description);
      assert.ok(tool.parameters.properties);
      for (const [field, value] of Object.entries(job.defaults ?? {})) {
        assert.deepEqual(tool.parameters.properties[field].default, value, name + "." + field);
      }
      assert.ok(!("yaml" in tool));
      assert.equal(tool.access, job.expose === false ? "batch" : ["upload", "download"].includes(name) ? "local" : "public");
    }
    assert.deepEqual(data.tools.manage_project.parameters.properties.action.enum,
      ["list", "bind", "replace", "unbind", "get_task", "reset_task", "update_task"]);
    assert.ok(!data.tools.manage_agent.parameters.properties.action.enum.includes("bind"));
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
    assert.ok(fields.key.description);
    assert.equal(fields.value.$ref, "#/$defs/JsonValue");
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
    assert.ok(reference.includes(data.tools.reminder_inbox.panels.description.source));
    assert.equal(data.tools.reminder_outbox.access, "batch");
    assert.ok(!reference.includes(data.tools.reminder_outbox.panels.description.source));
    for (const [name, syntax, delimiter] of [["shell", "sh", "SH"], ["python", "python", "PY"]]) {
      const description = data.tools[name].panels.writable.source;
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
      const panels = data.tools[name].panels;
      const description = panels.writable ?? panels.description;
      const samples = [...description.source.matchAll(/`(\{[^`\n]*\})`/g)];
      assert.ok(section.includes(description.source.split("\n")[0]), name);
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
          const step = await yaml("reme/plugins/" + steps[job] + ".yaml");
          assert.equal(definition.panels.template.source, step[job + "_description" + suffix]);
          assert.equal(definition.dynamic, true);
        }
        assert.ok(definition.parameters.properties);
        assert.doesNotMatch(JSON.stringify(definition.parameters), /"description_zh":/);
        assert.ok(!("yaml" in definition));
      }
      const source = name === "auto-finance" ? finance : await yaml(`reme/plugins/auto_${config.backend}/components/agent.yaml`);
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
    assert.deepEqual(Object.keys(data.tools.shell.parameters.properties).sort(), ["cmd", "execution_timeout"]);
    assert.match(data.tools.shell.parameters.properties.cmd.description, lang === "zh" ? /命令/ : /command/i);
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
  assert.deepEqual(field("search", "tags").types, ["string[]"]);
  assert.deepEqual(field("traverse", "path").types, ["string", "string[]"]);
  assert.deepEqual(rows("read_inbox"), []);

  assert.equal(parameterMode(tools.reminder_outbox.parameters), "action");
  assert.equal(rows("reminder_outbox").length, 6);
  assert.equal(field("reminder_outbox", "action").defaultText, '"list"');
  assert.equal(field("reminder_outbox", "action", "list").status, "optional");
  assert.equal(field("reminder_outbox", "action", "add").status, "required");
  for (const name of ["priority", "content"]) {
    assert.equal(field("reminder_outbox", name).status, "conditional");
    assert.equal(field("reminder_outbox", name, "add").status, "required");
    assert.equal(field("reminder_outbox", name, "list").status, "excluded");
  }
  assert.deepEqual(field("reminder_outbox", "priority").values, ["P0", "P1", "P2"]);
  assert.equal(field("reminder_outbox", "notice_id", "cancel").status, "required");
  assert.equal(field("reminder_outbox", "include_read_hours", "list").status, "optional");
  for (const name of ["notice_id", "status", "include_read_hours"]) {
    assert.equal(field("reminder_outbox", name, "add").status, "excluded");
  }
  assert.equal(field("reminder_inbox", "status", "mark_read").status, "excluded");
  assert.equal(field("reminder_inbox", "notice_id", "mark_read").status, "required");
  assert.equal(field("reminder_outbox", "include_read_hours", "cancel").status, "excluded");
  assert.equal(field("manage_agent", "task", "list").status, "excluded");
  assert.equal(field("manage_agent", "task", "update_task").status, "required");
  assert.equal(parameterMode(tools.manage_agent.parameters), "action");
  assert.equal(field("manage_agent", "action").defaultText, '"list"');
  assert.equal(field("manage_agent", "agent_name", "reset_task").status, "required");
  assert.equal(field("manage_project", "project_name", "get_task").status, "required");
  assert.equal(field("manage_agent", "agent_name", "enable").status, "required");
  assert.equal(field("manage_project", "project_name", "list").status, "optional");
  assert.equal(field("manage_project", "agent_name", "bind"), undefined);
  assert.equal(field("manage_project", "paths", "unbind").status, "required");
  assert.equal(alternatives(tools.search.parameters, messages.zh).length, 2);
  assert.match(field("search", "page").hints[0], /query.*不可用/);
  assert.match(field("list_context", "type").hints[0], /harness.*session_id.*group_by.*session/);
});

test("the home demo uses the PyPI and File System options from both quick starts", async () => {
  const { start, notes } = JSON.parse(await readFile(path.join(generatedDir, ".vitepress/project-setup.json"), "utf8"));
  for (const day of ["mon", "tue"]) assert.ok(notes.includes(`> "$dir/${day}.md"`));
  assert.match(notes, /set -C/);
  const pypi = 'pip install "reme-ai[core]"';
  const source = 'git clone https://github.com/agentscope-ai/ReMe.git\ncd ReMe\npip install -e ".[core]"';
  const fileSystem = "reme start config=file_system";
  const commands = [pypi, source, fileSystem, "reme start", "reme health_check"];
  assert.equal(start, [pypi, fileSystem].join("\n"));
  for (const lang of ["en", "zh"]) {
    const bashBlocks = async (guide) => {
      const page = await readFile(path.join(generatedDir, lang, guide + ".md"), "utf8");
      return [...page.matchAll(/^```bash\n([\s\S]*?)\n```$/gm)].map(([, code]) => code);
    };
    for (const guide of ["overview", "installation"]) {
      const blocks = await bashBlocks(guide);
      assert.deepEqual(blocks.slice(0, commands.length), commands, lang + "/" + guide);
    }
    assert.equal((await bashBlocks("quick_start_agent"))[0], start);
    const deployment = await readFile(path.join(generatedDir, lang, "deployment.md"), "utf8");
    assert.ok(deployment.includes("(./installation.md#install)"));
    assert.ok(deployment.includes("(./installation.md#file-system)"));
    assert.ok(deployment.includes("docker compose") && deployment.includes("healthy"));
    for (const guide of ["quick_start", "file_system", "memory_fs"]) {
      const page = await readFile(path.join(generatedDir, lang, guide + ".md"), "utf8");
      assert.ok(page.includes(".reme/project/mailer/tue.md"), lang + "/" + guide);
    }
  }
});

test("the README demo hands off two Shell notes through Python to list_context", async () => {
  for (const lang of ["en", "zh"]) {
    const overview = await readFile(path.join(generatedDir, lang, "overview.md"), "utf8");
    const notes = overview.match(/^reme shell <<'SH'\n[\s\S]+?^SH$/m)[0];
    const handoff = overview.match(/^reme python <<'PY'\n[\s\S]+?^PY$/m)[0];
    const sessionDir = "remefs://session/demo/mail-42";
    assert.ok(notes.includes(`dir=${sessionDir}`));
    assert.match(notes, /set -C/);
    assert.ok(handoff.includes(`root = "${sessionDir}"`));
    for (const day of ["mon", "tue"]) {
      assert.ok(notes.includes(`> "$dir/${day}.md"`));
      assert.ok(handoff.includes(`f"{root}/${day}.md"`));
    }
    assert.ok(handoff.includes('reme.sort("-u",'));
    assert.ok(handoff.includes('f"{root}/SUMMARY.md"'));
    assert.ok(handoff.includes("reme.tee(summary, stdin=tasks)"));
    assert.doesNotMatch(handoff, /\.(exit_code|truncated|changed_paths|stderr)\b/);
    assert.deepEqual(overview.match(/^reme list_context\b.*$/gm), ["reme list_context"]);
    const sessions = JSON.parse(overview.match(/^```json\n([\s\S]+?)\n```$/m)[1]);
    assert.deepEqual(sessions, [{
      harness: "demo",
      session_id: "mail-42",
      path: sessionDir,
      summary: "Check the logs for mail 42\nTest retries after a timeout",
    }]);
  }
});
