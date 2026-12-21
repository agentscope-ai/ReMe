import { cp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parse as parseYaml } from "yaml";
import { agentReference, formatPrompt, localizedParameters, localizedText, referenceMarkdown } from "./agent-reference.mjs";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repoDir = path.resolve(siteDir, "..");
const outputDir = path.join(siteDir, ".generated", process.argv.includes("--stage-prompts") ? "prompts-next" : "site");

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

// Job API and Tool use the same categories, but each has its own visibility rules.
const jobGroups = [
  { id: "files", zh: "文件操作", en: "Files", expanded: true, names: ["shell", "python", "apply_patch", "view_image", "upload", "download", "list_notes", "update_frontmatter"] },
  { id: "retrieval", zh: "索引", en: "Index", names: ["search", "list_tags", "traverse"] },
  { id: "agent", zh: "管理", en: "Management", names: ["read_inbox", "list_context", "manage_agent", "manage_reminder"] },
  { id: "system", zh: "系统", en: "System", names: ["health_check", "help", "version"] },
];

function groupJobs(names, language) {
  const remaining = new Set(names);
  const groups = [];
  for (const group of jobGroups) {
    const members = group.names.filter(name => remaining.delete(name));
    if (members.length) groups.push({ id: group.id, text: group[language], names: members, expanded: group.expanded });
  }
  if (remaining.size) groups.push({ text: language === "zh" ? "其他" : "Other", names: [...remaining] });
  return groups;
}

function cliExamples(name, job, aliases) {
  if (name === "list_notes") return ["reme list_notes path=remefs://project/mailer"];
  if (name === "update_frontmatter") return ["reme update_frontmatter path=remefs://project/mailer/mon.md key=my_key value=my_value"];
  if (name === "list_tags") return ["reme list_tags path=remefs://project/mailer order_by=file_count order=desc page_size=5"];
  if (name === "traverse") return ["reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1"];
  if (name === "list_context") return [
    "reme list_context type=session limit=3",
    "reme list_context type=session harness=codex session_id=mail-42",
    "reme list_context type=global",
    "reme list_context type=project project_name=mailer",
  ];
  if (name === "manage_agent") return [
    "reme manage_agent action=list",
    "reme manage_agent action=list_projects",
    `reme manage_agent action=bind project_name=mailer paths='["/work/mailer"]'`,
    "reme manage_agent action=get_task project_name=mailer",
  ];
  if (name === "manage_reminder") return [
    "reme manage_reminder action=list",
    "reme manage_reminder action=list status=all",
    "reme manage_reminder action=list notice_id=NOTICE_ID",
    "reme manage_reminder action=mark_read notice_id=NOTICE_ID",
  ];
  if (name === "view_image") return ["reme view_image path=remefs://project/mailer/board.png detail=high"];
  if (name === "shell") return ['reme shell cmd="cat remefs://project/mailer/tue.md"'];
  if (name === "apply_patch") return ["reme apply_patch < changes.patch"];
  if (name === "python") return [`reme python code="print(reme.ls('remefs://project/mailer'))"`];
  if (name === "search") return ['reme search query="mail accepted" path=remefs://project/mailer limit=1 context_lines=0'];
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
  const requirements = [];
  for (const rule of parameters.allOf || []) {
    const action = rule.if?.properties?.action;
    if (!action) continue;
    const actions = (action.enum || [action.const]).map((value) => "`" + value + "`").join(" / ");
    if (rule.then?.required?.includes(name)) requirements.push(actions);
    if (rule.else?.required?.includes(name)) requirements.push(zh ? `除 ${actions} 外` : `except ${actions}`);
    if (rule.then?.oneOf?.some(option => option.required?.includes(name))) {
      requirements.push(actions + (zh ? " 二选一" : " (one of two)"));
    }
  }
  if (requirements.length) return requirements.join(zh ? "，" : ", ");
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

function buildJobReference(config, language, baseJobs, tools) {
  const isZh = language === "zh";
  const allowed = config.service?.jobs;
  const jobs = Object.keys(config.jobs || {}).filter(name => {
    const job = config.jobs[name];
    if (allowed && !allowed.includes(name)) return false;
    if (job.enabled === false || job.backend === "background") return false;
    return (job.exposure ?? (job.backend === "cron" ? "internal" : "tool")) !== "internal";
  });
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

  for (const { text, names } of groupJobs(jobs, language)) {
    lines.push(`## ${text}`, "");
    for (const name of names) {
      const job = config.jobs[name];
      const tool = tools[name];
      const parameters = structuredClone(tool?.parameters ?? localizedParameters(job.parameters ?? {}, language));
      if (name === "manage_reminder") {
        // The public Job acts as recipient. The prompt explorer shows both roles.
        for (const field of ["priority", "content", "include_read_hours"]) delete parameters.properties[field];
        delete parameters.not;
        const actions = ["list", "mark_read"];
        parameters.properties.action.enum = actions;
        parameters.allOf = parameters.allOf.filter(rule => actions.includes(rule.if.properties.action.const));
      }
      const properties = parameters.properties ?? {};
      // The Job reference describes a normal call. The prompt explorer keeps every flag and placeholder.
      let summary = tool?.description ?? localizedText(job, "description", language);
      if (tool?.dynamic) {
        const writable = job.steps[0].write_paths?.length && !config.components.file_system.default.read_only;
        summary = formatPrompt(summary, [writable ? "writable" : "readonly", "recipient"]);
      }
      const preset = name in baseJobs ? "file_system · default" : "default";
      // Keep newlines in scripts and literal pipes and redirects in inline JSON.
      const description = summary.split(/(^```[^\n]*\n[\s\S]*?^```$|`[^`\n]+`)/m)
        .map(part => part.startsWith("`") ? part : part.split("\n").map(markdownCell).join("\n"))
        .join("");
      lines.push(`### \`${name}\``, "", description, "", preset, "");
      lines.push("```bash", ...cliExamples(name, job, config.service?.cli_aliases || {}), "```", "");
      if (job.backend !== "stream" && (job.exposure ?? "tool") === "tool" && !["upload", "download"].includes(name)) {
        lines.push("MCP · `reme_" + name + "`", "");
      }
      if (name === "upload" || name === "download") {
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
      if (name === "list_notes") {
        lines.push(isZh
          ? "参见[列出目录中的笔记](../file_system.md#list-notes)。"
          : "See [list notes in a directory](../file_system.md#list-notes).", "");
      }
      if (name === "update_frontmatter") {
        lines.push(isZh
          ? "参见[自定义 Markdown 文件头](../file_system.md#frontmatter)。"
          : "See [custom Markdown front matter](../file_system.md#frontmatter).", "");
      }
      if (name === "search") {
        lines.push(isZh
          ? "参见[关键词和标签检索示例](../memory_search.md)。"
          : "See [keyword and tag search examples](../memory_search.md).", "");
      }
      if (name === "list_tags") {
        lines.push(isZh
          ? "参见[标签计数、翻页与查找对应文件](../indexes/tags.md#list-tags)。"
          : "See [tag counts, pagination and finding the matching files](../indexes/tags.md#list-tags).", "");
      }
      if (name === "traverse") {
        lines.push(isZh
          ? "参见[链接方向、深度和多起点示例](../indexes/links.md#traverse)。"
          : "See [link directions, depth and multiple starting notes](../indexes/links.md#traverse).", "");
      }
      if (name === "list_context") {
        lines.push(isZh
          ? "参见[按场景选择参数和解读查询结果](../context.md#list-context)。"
          : "See [query combinations and example results](../context.md#list-context).", "");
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

await rm(outputDir, { recursive: true, force: true });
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
  .filter((entry) => entry.isDirectory() && !/_[a-z]{2,8}$/.test(entry.name) && !entry.name.startsWith("."))
  .map((entry) => entry.name).sort((a, b) => a === "reme" ? -1 : b === "reme" ? 1 : a.localeCompare(b));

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
  const data = await agentReference(repoDir, language, skillNames, defaultConfig);
  data.toolGroups = groupJobs(Object.keys(data.tools), language);
  await writeFile(path.join(outputDir, ".vitepress", `agents-${language}.json`), JSON.stringify(data));
  for (const [page, kind] of [["reference/skills", "skill"], ["prompts", "agent"]]) {
    await writeFile(path.join(outputDir, language, page + ".md"), referenceMarkdown(data, language, kind));
  }
  sourceMap[`${language}/reference/skills.md`] = "reme/builtin/skills";
  sourceMap[`${language}/prompts.md`] = "reme/components/context_agent";
  await writeFile(destination, buildJobReference(defaultConfig, language, baseConfig.jobs, data.tools));
  sourceMap[`${language}/reference/jobs.md`] = "reme/builtin/config/default.yaml";
}

await writeFile(path.join(outputDir, ".source-map.json"), `${JSON.stringify(sourceMap, null, 2)}\n`);
