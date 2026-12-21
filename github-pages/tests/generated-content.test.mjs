import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { parse as parseYaml } from "yaml";
import { formatPrompt, localizedParameters } from "../scripts/agent-reference.mjs";
import { alternatives, parameterMode, parameterRows } from "../../docs/.vitepress/theme/tool-parameters.mjs";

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
    "prompts.md",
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
    "shell", "apply_patch", "view_image", "python", "upload", "download", "list_notes", "update_frontmatter",
    "search", "list_tags", "traverse", "health_check", "help", "version",
    "manage_reminder", "list_context", "manage_agent",
  ];

  for (const language of ["zh", "en"]) {
    const reference = await readFile(path.join(generatedDir, language, "reference", "jobs.md"), "utf8");
    assert.doesNotMatch(reference, /read_inbox|watch_codex|run_auto_project|run_auto_dream/);
    assert.match(reference, /reme list_context type=session/);
    assert.match(reference, /reme manage_agent action=list_projects/);
    assert.ok(reference.includes(`reme manage_agent action=bind project_name=mailer paths='["/work/mailer"]'`));
    assert.match(reference, /reme manage_agent action=get_task project_name=mailer/);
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
    for (const name of ["reme", "record-skill", "index-skill"]) {
      const file = path.join(repoDir, "reme/builtin/skills", name + (lang === "zh" ? "_zh" : ""), "SKILL.md");
      const raw = (await readFile(file, "utf8")).replaceAll("\r\n", "\n");
      assert.ok(skills.includes(raw.slice(raw.indexOf("\n---\n") + 5).trim()));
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
    assert.ok(reference.includes("| `notice_id` | `string` | `mark_read` |"));
    assert.ok(!reference.includes("| `include_read_hours` |"));
    assert.ok(reference.includes("| `action` | `list / mark_read` |"));
    assert.ok(reference.includes("| `task` | `string` | `update_task` |"));
    assert.match(reference, /\| `query` \| `string` \| (one of|任选其一) \|/);
  }
});

test("prompt templates keep matching flags and localize nested parameter descriptions", () => {
  const template = "Shell\n[readonly] read\n[writable] write\n{path}";
  assert.equal(formatPrompt(template, ["readonly"]), "Shell\nread\n{path}");
  assert.equal(formatPrompt(template, ["writable"]), "Shell\nwrite\n{path}");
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

test("the prompt explorer assembles each localized agent and includes its tools inline", async () => {
  const yaml = async file => parseYaml(await readFile(path.join(repoDir, file), "utf8"));
  const defaults = await yaml("reme/builtin/config/default.yaml");
  const files = await yaml("reme/builtin/config/file_system.yaml");
  const simple = [
    "list_context", "manage_agent", "help", "version", "health_check", "upload", "download",
    "apply_patch", "view_image", "list_notes", "update_frontmatter", "list_tags", "search", "traverse",
  ];
  const steps = {
    shell: "file_system/execution", python: "file_system/execution",
    read_inbox: "inbox/read_inbox", manage_reminder: "inbox/manage_reminder",
  };
  const plugin = await yaml("plugins/auto-finance/src/reme_auto_finance/plugin.yaml");
  const configs = { ...defaults.components.context_agent, ...plugin.application_defaults.components.context_agent };
  const system = await yaml("reme/components/agent/agent_wrapper/base.yaml");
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
      assert.equal(tool.description, job["description" + suffix]);
      assert.ok(tool.parameters.properties);
      assert.ok(!("yaml" in tool));
      assert.equal(tool.access, ["upload", "download"].includes(name) ? "local" : "public");
    }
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
    assert.deepEqual(fields.value.anyOf.map(option => option.type), ["string", "number", "boolean", "array", "object", "null"]);
    assert.equal(data.tools.read_inbox.access, "batch");
    const reference = await readFile(path.join(generatedDir, lang, "reference/jobs.md"), "utf8");
    assert.doesNotMatch(reference, /\[(batch|default|recipient|sender)\]|\{tag_key\}|\{directory\}/);
    for (const [name, tool] of Object.entries(data.tools)) {
      if (!tool.parameters.properties?.action) continue;
      for (const [, sample] of tool.description.matchAll(/`(\{[^`\n]*\})`/g)) {
        assert.ok(Object.hasOwn(JSON.parse(sample), "action"), name + " " + sample);
      }
    }
    const reminder = data.tools.manage_reminder.description;
    assert.ok(reminder.lastIndexOf("[recipient]") < reminder.indexOf("[sender]"));
    for (const tag of ["recipient", "sender"]) {
      const lines = reminder.split("\n").filter(line => line.startsWith("[" + tag + "] "));
      assert.ok(lines.length > 0);
      for (const line of lines) assert.equal(reference.includes(line.slice(tag.length + 3)), tag === "recipient");
    }
    for (const [name, syntax, delimiter] of [["shell", "sh", "SH"], ["python", "python", "PY"]]) {
      const description = data.tools[name].description;
      assert.match(description, /\[writable\]/);
      assert.match(description, /\[readonly\]/);
      assert.doesNotMatch(description, /\[(batch|harness|default)\]|\{directory\}/);
      const script = description.split("```" + syntax + "\n")[1].split("\n```")[0];
      assert.ok(reference.includes(script));
      const guide = await readFile(path.join(generatedDir, lang, name + ".md"), "utf8");
      assert.ok(guide.includes(`reme ${name} <<'${delimiter}'\n${script}\n${delimiter}`));
    }
    const patch = data.tools.apply_patch.description.split("```text\n")[1].split("\n```")[0];
    const filesGuide = await readFile(path.join(generatedDir, lang, "file_system.md"), "utf8");
    assert.ok(reference.includes(data.tools.apply_patch.description));
    assert.equal(reference.match(/^- `\*\*\* (?:Update File|Add File|Move to|Delete File): URI`/gm)?.length, 4);
    assert.ok(filesGuide.includes("reme apply_patch <<'PATCH'\n" + patch + "\nPATCH"));
    assert.ok(reference.includes(data.tools.manage_agent.description));
    for (const name of ["shell", "python", "view_image", "list_context", "manage_agent", "list_notes", "update_frontmatter"]) {
      const section = reference.split("### `" + name + "`")[1].split("\n##")[0];
      const samples = [...data.tools[name].description.matchAll(/`(\{[^`\n]*\})`/g)];
      assert.ok(samples.length > 0, name);
      for (const [, sample] of samples) {
        assert.ok(section.includes("`" + sample + "`"), sample);
      }
    }
    for (const [name, config] of Object.entries(configs)) {
      const agent = data.agents[name];
      assert.deepEqual(agent.skills, config.skills);
      assert.deepEqual(agent.tools, config.job_tools);
      for (const job of config.job_tools) {
        const definition = data.tools[job];
        if (steps[job]) {
          const step = await yaml("reme/steps/" + steps[job] + ".yaml");
          assert.equal(definition.description, step[job + "_description" + suffix]);
          assert.equal(definition.dynamic, true);
        }
        assert.ok(definition.parameters.properties);
        assert.doesNotMatch(JSON.stringify(definition.parameters), /"description_zh":/);
        assert.ok(!("yaml" in definition));
      }
      const source = name === "auto-finance" ? finance : await yaml(`reme/components/context_agent/${config.backend}.yaml`);
      assert.equal(agent.template, source["task" + suffix] ?? source.task);
      assert.ok(agent.template.includes("{path}"));
      assert.ok(agent.query.includes(agent.target));
      assert.ok(agent.query.includes("reme_read_inbox()"));
      assert.equal(agent.query, agent.template.replaceAll("{path}", agent.target)
        .replaceAll("{current_time}", "2026-06-01T12:30:00+08:00"));
      const bodies = config.skills.map(key => data.skills[key].body);
      const base = defaults.components.agent_wrapper[config.agent_wrapper].base_system_prompt ?? system["base_system_prompt" + suffix];
      assert.equal(agent.system, [base, ...bodies].join("\n\n"));
    }
    const generation = defaults.jobs.shell.parameters.properties.expected_generation;
    assert.equal(data.tools.shell.parameters.properties.expected_generation.description,
      generation["description" + suffix]);
  }
});

test("tool parameter views preserve types, defaults, nested fields and action rules", async () => {
  const { tools } = JSON.parse(await readFile(path.join(generatedDir, ".vitepress/agents-zh.json"), "utf8"));
  const rows = (name, mode) => parameterRows(tools[name].parameters, true, mode);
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
  assert.equal(alternatives(tools.search.parameters, true).length, 2);
  assert.match(field("search", "page").hints[0], /query.*不可用/);
  assert.match(field("list_context", "type").hints[0], /harness.*session_id.*group_by.*session/);
});
