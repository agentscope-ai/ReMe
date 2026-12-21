import { cp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parse as parseYaml } from "yaml";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repoDir = path.resolve(siteDir, "..");
const outputDir = path.join(siteDir, ".generated", "site");

const externalDocuments = [
  ["zh/overview.md", "README_ZH.md"],
  ["en/overview.md", "README.md"],
  ["zh/contributing.md", "CONTRIBUTING_ZH.md"],
  ["en/contributing.md", "CONTRIBUTING.md"],
  ["zh/performance.md", "benchmark/performance/README_ZH.md"],
  ["en/performance.md", "benchmark/performance/README.md"],
  ["zh/plugins/auto-finance.md", "plugins/auto-finance/README.md"],
];

const overviewRewrites = [
  ['href="./LICENSE"', 'href="https://github.com/agentscope-ai/ReMe/blob/main/LICENSE"'],
  ['href="./README.md"', 'href="/en/overview"'],
  ['href="./README_ZH.md"', 'href="/zh/overview"'],
  ['src="docs/figure/', 'src="../figure/'],
  ["(https://reme.agentscope.io/", "(/"],
  ["(benchmark/performance/README_ZH.md", "(/zh/performance"],
  ["(benchmark/performance/README.md", "(/en/performance"],
  ["(benchmark/", "(https://github.com/agentscope-ai/ReMe/blob/main/benchmark/"],
  ["(reme/builtin/skills/", "(https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/"],
];

const overviewHeaders = {
  "README.md": "---\ntitle: ReMe Overview\ndescription: Use shell commands and Python to manage memory files with ReMe. Enable the Context Layer to share session summaries and project context across agents.\n---\n\n",
  "README_ZH.md": "---\ntitle: ReMe 项目介绍\ndescription: 用 ReMe 的 Shell 和 Python 读写记忆文件，开启 Context Layer 自动整理会话，让不同 Agent 共享会话概览和项目上下文。\n---\n\n",
};

const groupNames = {
  zh: { system: "系统与诊断", retrieval: "检索与图谱", files: "文件操作", agent: "智能体与会话" },
  en: { system: "System and diagnostics", retrieval: "Retrieval and graph", files: "File operations", agent: "Agents and sessions" },
};

function jobGroup(name) {
  if (["shell", "python", "apply_patch", "view_image", "upload", "download", "update_frontmatter"].includes(name)) return "files";
  if (["search", "list_tags", "traverse"].includes(name)) return "retrieval";
  if (["list_context", "manage_agent", "list_projects", "manage_reminder"].includes(name)) return "agent";
  return "system";
}

function cliExamples(name, job, aliases) {
  if (name === "update_frontmatter") return ['reme update_frontmatter path=remefs://project/mailer/tue.md key=description value="Mail delivery"'];
  if (name === "list_tags") return ["reme list_tags path=remefs://project/mailer"];
  if (name === "traverse") return ["reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1"];
  if (name === "list_context") return ["reme list_context type=session"];
  if (name === "list_projects") return ["reme list_projects"];
  if (["manage_agent", "manage_reminder"].includes(name)) return [`reme ${name} action=list`];
  if (name === "view_image") return ["reme view_image path=remefs://project/mailer/board.png"];
  if (name === "shell") return ['reme shell cmd="cat remefs://project/mailer/tue.md"'];
  if (name === "apply_patch") return ["reme apply_patch < changes.patch"];
  if (name === "python") return [`reme python code="print(reme.ls('remefs://project/mailer'))"`];
  if (name === "search") return ['reme search query="TODO" limit=5'];
  // Transfers read a local path on the client and use a dedicated HTTP transport.
  if (name === "upload") return ['reme upload local_path="$PWD/plan.md" remefs_path=remefs://project/mailer/plan.md'];
  if (name === "download") return ['reme download remefs_path=remefs://project/mailer/plan.md local_path="$PWD/copy.md"'];

  const actions = Object.keys(aliases).filter((action) => aliases[action] === name);
  const args = Object.keys(job.parameters?.properties || {}).length ? " ..." : "";
  return (actions.length ? actions : [name]).map((action) => `reme ${action}${args}`);
}

function typeLabel(schema = {}) {
  const choices = schema.oneOf || schema.anyOf;
  if (choices) return choices.map(typeLabel).join(" or ");
  if (schema.enum) return schema.enum.join(" / ");
  if (schema.const !== undefined) return String(schema.const);
  if (schema.type === "array") return `${typeLabel(schema.items || {})}[]`;
  return schema.type || "any";
}

// These are the action-dependent requirements used by the built-in Job schemas.
function requirement(name, parameters, zh) {
  if (parameters.required?.includes(name)) return zh ? "是" : "yes";
  for (const rule of parameters.allOf || []) {
    const action = rule.if?.properties?.action;
    if (!action) continue;
    const actions = (action.enum || [action.const]).map((value) => "`" + value + "`").join(" / ");
    if (rule.then?.required?.includes(name)) return actions;
    if (rule.else?.required?.includes(name)) return zh ? `除 ${actions} 外` : `except ${actions}`;
  }
  if (parameters.anyOf?.some((option) => option.required?.includes(name))) return zh ? "任选其一" : "one of";
  return zh ? "否" : "no";
}

function parameterNotes(schema) {
  const notes = [];
  if (schema.description) notes.push(schema.description);
  if (schema.minimum !== undefined) notes.push(`≥ ${schema.minimum}`);
  if (schema.maximum !== undefined) notes.push(`≤ ${schema.maximum}`);
  if (schema.required) notes.push(schema.required.map((name) => "`" + name + "`").join(", "));
  return markdownCell(notes.join(" · ") || "—");
}

function markdownCell(value) {
  if (value === undefined) return "—";
  const rendered = typeof value === "string" ? value : JSON.stringify(value);
  return rendered
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll("|", "\\|")
    .replaceAll("\n", " ");
}

function buildJobReference(config, language, baseJobs) {
  const isZh = language === "zh";
  const allowed = config.service?.jobs;
  const jobs = Object.entries(config.jobs || {}).filter(([name, job]) => {
    if (allowed && !allowed.includes(name)) return false;
    if (job.enabled === false || job.backend === "background") return false;
    return (job.exposure ?? (job.backend === "cron" ? "internal" : "tool")) !== "internal";
  });
  const sections = new Map();

  for (const [name, job] of jobs) {
    const group = jobGroup(name);
    if (!sections.has(group)) sections.set(group, []);
    sections.get(group).push([name, job]);
  }

  const lines = [
    "---",
    `title: ${isZh ? "Job API 参考" : "Job API Reference"}`,
    `description: ${isZh ? "从内置配置自动生成的可调用 Job、参数和服务边界。" : "Callable jobs, parameters, and service boundaries generated from the built-in configurations."}`,
    "---",
    "",
    `# ${isZh ? "Job API 参考" : "Job API Reference"}`,
    "",
    isZh
      ? "先运行 `reme help` 查看当前服务的命令。下面的 CLI 示例使用默认 HTTP 服务。需要 MCP 时，使用示例下方列出的工具名。本页根据 `file_system.yaml` 和 `default.yaml` 生成。"
      : "Run `reme help` to list commands on your service. The CLI examples use the default HTTP service. For MCP, use the tool name below each applicable example. This page is generated from `file_system.yaml` and `default.yaml`.",
    "",
    isZh
      ? "> 以下仅列出内置预设对外开放的 Job。后台任务和默认私有的定时任务不在此列。"
      : "> These presets keep background and scheduled jobs private. Only public jobs are listed.",
    "",
  ];

  for (const [group, entries] of sections) {
    lines.push(`## ${groupNames[language][group]}`, "");
    for (const [name, job] of entries) {
      const properties = { ...job.parameters?.properties };
      const parameters = { ...job.parameters };
      const preset = name in baseJobs ? "file_system · default" : "default";
      lines.push(`### \`${name}\``, "", markdownCell(job.description || ""), "", preset, "");
      lines.push("```bash", ...cliExamples(name, job, config.service?.cli_aliases || {}), "```", "");
      if (job.backend !== "stream" && (job.exposure ?? "tool") === "tool" && !["upload", "download"].includes(name)) {
        lines.push("MCP · `reme_" + name + "`", "");
      }
      if (name === "upload" || name === "download") {
        properties.local_path = { type: "string", description: isZh ? "Agent 本机绝对路径" : "Absolute path on the agent machine" };
        properties.overwrite = { type: "boolean", default: false, description: isZh ? "允许替换不同内容" : "Replace different content" };
        parameters.required = [...(parameters.required || []), "local_path"];
        lines.push(
          isZh
            ? "下表适用于 CLI 和[本地 MCP](../integration.md#file-transfers)。HTTP 只传输文件内容和工作区地址。"
            : "The table covers CLI and [local MCP](../integration.md#file-transfers). HTTP streams the file contents using the workspace URI.",
          "",
        );
      }
      if (!Object.keys(properties).length) {
        lines.push(isZh ? "无参数。" : "No parameters.", "");
        continue;
      }
      if (name === "search") {
        lines.push(isZh
          ? "传入查询词或非空标签列表，也可组合使用。[按关键词检索](../memory_search.md)时省略 `page`。只按标签检索时省略 `context_lines`。"
          : "Supply a query, a nonempty tag list or both. Omit `page` for [keyword search](../memory_search.md) and `context_lines` for tag-only search.", "");
      }
      if (name === "list_context") {
        lines.push(isZh
          ? "会话专用筛选项包括 `harness`、`session_id`、`group_by`。`project_name` 适用于会话和项目。见[跨会话查询](../context.md)。"
          : "Use `harness`, `session_id` and `group_by` for sessions only. Use `project_name` for sessions or projects. See [shared context](../context.md).", "");
      }
      lines.push(
        isZh
          ? "| 参数 | 类型 | 必填 | 默认值 | 说明 |"
          : "| Parameter | Type | Required | Default | Description |",
        "|---|---|---:|---|---|",
      );
      for (const [parameter, schema] of Object.entries(properties)) {
        lines.push(
          `| \`${parameter}\` | \`${markdownCell(typeLabel(schema))}\` | ${requirement(parameter, parameters, isZh)} | ${markdownCell(schema.default)} | ${parameterNotes(schema)} |`,
        );
      }
      lines.push("");
    }
  }
  return `${lines.join("\n")}\n`;
}

await rm(path.join(siteDir, ".generated"), { recursive: true, force: true });
await mkdir(outputDir, { recursive: true });
await cp(path.join(repoDir, "docs"), outputDir, {
  recursive: true,
  filter: (source) => ![".DS_Store", "plans"].includes(path.basename(source)),
});
await cp(path.join(siteDir, "public", "CNAME"), path.join(outputDir, "public", "CNAME"));
await cp(path.join(siteDir, "public", "favicon.svg"), path.join(outputDir, "public", "reme-icon.svg"));

const sourceMap = {};
for (const [destination, source] of externalDocuments) {
  const destinationPath = path.join(outputDir, destination);
  await mkdir(path.dirname(destinationPath), { recursive: true });
  let content = await readFile(path.join(repoDir, source), "utf8");
  if (overviewHeaders[source]) {
    for (const [from, to] of overviewRewrites) content = content.replaceAll(from, to);
    content = overviewHeaders[source] + content.replaceAll("(docs/" + destination.split("/")[0] + "/", "(./");
  }
  await writeFile(destinationPath, content);
  sourceMap[destination] = source;
}

function mergeConfig(base, update) {
  const result = { ...base };
  for (const [key, value] of Object.entries(update)) {
    const nested = value && typeof value === "object" && !Array.isArray(value);
    result[key] = nested ? mergeConfig(result[key] || {}, value) : value;
  }
  return result;
}

async function loadConfig(filename, ancestors = []) {
  if (ancestors.includes(filename)) throw new Error(`Config inheritance cycle: ${filename}`);
  const { extends: parents = [], ...config } = parseYaml(await readFile(filename, "utf8"));
  let merged = {};
  for (const parent of typeof parents === "string" ? [parents] : parents) {
    const source = path.resolve(path.dirname(filename), path.extname(parent) ? parent : `${parent}.yaml`);
    merged = mergeConfig(merged, await loadConfig(source, [...ancestors, filename]));
  }
  return mergeConfig(merged, config);
}

const skillsRoot = path.join(repoDir, "reme/builtin/skills");
const skillNames = (await readdir(skillsRoot, { withFileTypes: true }))
  .filter((entry) => entry.isDirectory() && !entry.name.endsWith("_zh") && !entry.name.startsWith("."))
  .map((entry) => entry.name).sort((a, b) => a === "reme" ? -1 : b === "reme" ? 1 : a.localeCompare(b));

async function buildSkills(lang) {
  const zh = lang === "zh";
  const lines = [
    zh ? "# 内置 Skills" : "# Built-in Skills", "",
    zh ? "普通会话从 reme 开始。其他 Skill 由 Context Agent 按任务加载。" :
      "Start with reme for a regular session. Context Agents load the other Skills according to their tasks.", "",
  ];
  for (const name of skillNames) {
    const directory = zh ? name + "_zh" : name;
    const file = path.join(skillsRoot, directory, "SKILL.md");
    const source = await readFile(file, "utf8");
    const metadata = parseYaml(source.split("---")[1]);
    const url = `https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/${directory}/SKILL.md`;
    lines.push(`## [${name}](${url})`, "", metadata.description, "");
  }
  await writeFile(path.join(outputDir, lang, "reference/skills.md"), lines.join("\n"));
  sourceMap[`${lang}/reference/skills.md`] = "reme/builtin/skills";
}

// The two tutorials and the interactive home page share the same runnable examples.
async function projectExamples(lang) {
  const tutorial = await readFile(path.join(outputDir, lang, "quick_start.md"), "utf8");
  const blocks = [...tutorial.matchAll(/^```(bash|text)\n([\s\S]*?)\n```$/gm)];
  return blocks.flatMap(([, type, command], index) => {
    const next = blocks[index + 1];
    return type === "bash" && next?.[1] === "text" ? [{ command, output: next[2] }] : [];
  });
}

const examples = await projectExamples("en");
if (examples.length !== 3 || JSON.stringify(examples) !== JSON.stringify(await projectExamples("zh"))) {
  throw new Error("Keep the three quick-start commands and their outputs in sync across languages.");
}
await writeFile(path.join(outputDir, ".vitepress", "project-demo.json"), JSON.stringify(examples, null, 2));

const baseConfig = await loadConfig(path.join(repoDir, "reme/builtin/config/file_system.yaml"));
const defaultConfig = await loadConfig(path.join(repoDir, "reme/builtin/config/default.yaml"));
for (const language of ["zh", "en"]) {
  const destination = path.join(outputDir, language, "reference", "jobs.md");
  await mkdir(path.dirname(destination), { recursive: true });
  await buildSkills(language);
  await writeFile(destination, buildJobReference(defaultConfig, language, baseConfig.jobs));
  sourceMap[`${language}/reference/jobs.md`] = "reme/builtin/config/default.yaml";
}

await writeFile(path.join(outputDir, ".source-map.json"), `${JSON.stringify(sourceMap, null, 2)}\n`);
