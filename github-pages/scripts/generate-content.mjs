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
  ["zh/plugins/finance-watch.md", "plugins/finance-watch/README.md"],
];

const archivedBenchmarks = [
  ["zh/benchmarks/beam.md", "benchmark/beam/README_ZH.md"],
  ["en/benchmarks/beam.md", "benchmark/beam/README.md"],
  ["zh/benchmarks/longmemeval.md", "benchmark/longmemeval/README_ZH.md"],
  ["en/benchmarks/longmemeval.md", "benchmark/longmemeval/README.md"],
  ["zh/benchmarks/memlens.md", "benchmark/memlens/docs/zh/evaluation.md"],
  ["en/benchmarks/memlens.md", "benchmark/memlens/docs/en/evaluation.md"],
  ["zh/benchmarks/mobilemem.md", "benchmark/mobilemem/docs/zh/evaluation.md"],
  ["en/benchmarks/mobilemem.md", "benchmark/mobilemem/docs/en/evaluation.md"],
  ["zh/benchmarks/pibench.md", "benchmark/pibench/README_ZH.md"],
  ["en/benchmarks/pibench.md", "benchmark/pibench/README.md"],
  ["zh/benchmarks/toolmemory.md", "benchmark/toolmemory/README_ZH.md"],
  ["en/benchmarks/toolmemory.md", "benchmark/toolmemory/README.md"],
];

const externalDocumentRewrites = {
  "README.md": [
    ['src="github-pages/public/favicon.svg"', 'src="/reme-icon.svg"'],
    ['href="./LICENSE"', 'href="https://github.com/agentscope-ai/ReMe/blob/main/LICENSE"'],
    ['href="./README.md"', 'href="/en/overview"'],
    ['href="./README_ZH.md"', 'href="/zh/overview"'],
    ['src="docs/figure/', 'src="../figure/'],
    ["(https://reme.agentscope.io/en/benchmarks/", "(/en/benchmarks/"],
    ["(reme/builtin/skills/", "(https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/"],
    ["(docs/en/", "(./"],
  ],
  "README_ZH.md": [
    ['src="github-pages/public/favicon.svg"', 'src="/reme-icon.svg"'],
    ['href="./LICENSE"', 'href="https://github.com/agentscope-ai/ReMe/blob/main/LICENSE"'],
    ['href="./README.md"', 'href="/en/overview"'],
    ['href="./README_ZH.md"', 'href="/zh/overview"'],
    ['src="docs/figure/', 'src="../figure/'],
    ["(https://reme.agentscope.io/zh/benchmarks/", "(/zh/benchmarks/"],
    ["(reme/builtin/skills/", "(https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/"],
    ["(docs/zh/", "(./"],
  ],
};

const externalDocumentPreambles = {
  "README.md": "---\ntitle: ReMe Overview\ndescription: Use shell commands and Python to manage memory files with ReMe. Enable the Context Layer to share handoffs and project context across agents.\n---\n\n",
  "README_ZH.md": "---\ntitle: ReMe 项目介绍\ndescription: 用 ReMe 的 Shell 和 Python 读写记忆文件，开启 Context Layer 自动整理会话，让不同 Agent 共享交接记录和项目上下文。\n---\n\n",
};

const groupNames = {
  zh: { system: "系统与诊断", retrieval: "检索与图谱", files: "文件操作", agent: "智能体与会话" },
  en: { system: "System and diagnostics", retrieval: "Retrieval and graph", files: "File operations", agent: "Agents and sessions" },
};

function jobGroup(name, job) {
  if (job.steps?.some((step) => step.file_system)) return "files";
  if (["search", "list_tags", "traverse"].includes(name)) return "retrieval";
  if (["list_context", "manage_agent", "list_projects", "manage_reminder"].includes(name)) return "agent";
  return "system";
}

function cliExamples(name, job, aliases) {
  if (name === "update_frontmatter") return ['reme update_frontmatter path=remefs://project/tue.md key=description value="Mail delivery"'];
  if (name === "list_tags") return ["reme list_tags path=remefs://project"];
  if (name === "traverse") return ["reme traverse path=remefs://project/tue.md direction=backward depth=1"];
  if (name === "list_context") return ["reme list_context type=session"];
  if (name === "list_projects") return ["reme list_projects"];
  if (["manage_agent", "manage_reminder"].includes(name)) return [`reme ${name} action=list`];
  if (name === "view_image") return ["reme view_image path=remefs://project/board.png"];
  if (name === "shell") return ['reme shell cmd="cat remefs://project/tue.md"'];
  if (name === "apply_patch") return ["reme apply_patch < changes.patch"];
  if (name === "python") return [`reme python code="print(reme.ls('remefs://project'))"`];
  if (name === "search") return ['reme search query="TODO" limit=5'];
  // Transfers read a local path on the client and use a dedicated HTTP transport.
  if (name === "upload") return ['reme upload local_path="$PWD/plan.md" remefs_path=remefs://project/plan.md'];
  if (name === "download") return ['reme download remefs_path=remefs://project/plan.md local_path="$PWD/copy.md"'];

  const actions = Object.keys(aliases).filter((action) => aliases[action] === name);
  const args = Object.keys(job.parameters?.properties || {}).length ? " ..." : "";
  return (actions.length ? actions : [name]).map((action) => `reme ${action}${args}`);
}

function typeLabel(schema = {}) {
  if (schema.oneOf) return schema.oneOf.map(typeLabel).join(" or ");
  if (schema.type === "array") return `${typeLabel(schema.items || {})}[]`;
  return schema.type || "any";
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
  const jobs = Object.entries(config.jobs || {}).filter(
    ([, job]) => job.enabled !== false && job.enable_serve !== false && !["background", "cron"].includes(job.backend),
  );
  const sections = new Map();

  for (const [name, job] of jobs) {
    const group = jobGroup(name, job);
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
      ? "> 后台 Job 和 Cron Job 不通过服务暴露，因此不列入调用参考。"
      : "> Background and cron jobs are not service-exposed and are omitted from the callable reference.",
    "",
  ];

  for (const [group, entries] of sections) {
    lines.push(`## ${groupNames[language][group]}`, "");
    for (const [name, job] of entries) {
      const properties = { ...job.parameters?.properties };
      const required = new Set(job.parameters?.required || []);
      const preset = name in baseJobs ? "file_system · default" : "default";
      lines.push(`### \`${name}\``, "", markdownCell(job.description || ""), "", preset, "");
      lines.push("```bash", ...cliExamples(name, job, config.service?.cli_aliases || {}), "```", "");
      if (job.backend !== "stream" && job.enable_serve !== false && job.enable_tool !== false && !["upload", "download"].includes(name)) {
        lines.push("MCP · `reme_" + name + "`", "");
      }
      if (name === "upload" || name === "download") {
        properties.local_path = { type: "string", description: isZh ? "Agent 本机绝对路径" : "Absolute path on the agent machine" };
        properties.overwrite = { type: "boolean", default: false, description: isZh ? "允许替换不同内容" : "Replace different content" };
        required.add("local_path");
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
      lines.push(
        isZh
          ? "| 参数 | 类型 | 必填 | 默认值 | 说明 |"
          : "| Parameter | Type | Required | Default | Description |",
        "|---|---|---:|---|---|",
      );
      for (const [parameter, schema] of Object.entries(properties)) {
        lines.push(
          `| \`${parameter}\` | \`${markdownCell(typeLabel(schema))}\` | ${required.has(parameter) ? (isZh ? "是" : "yes") : (isZh ? "否" : "no")} | ${markdownCell(schema.default)} | ${markdownCell(schema.description || "—")} |`,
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
  for (const [from, to] of externalDocumentRewrites[source] || []) content = content.replaceAll(from, to);
  content = `${externalDocumentPreambles[source] || ""}${content}`;
  await writeFile(destinationPath, content);
  sourceMap[destination] = source;
}

for (const language of ["zh", "en"]) {
  const destination = `${language}/memlens_256k_evaluation.md`;
  const title = language === "zh" ? "MemLens-256K 评测说明已迁移" : "MemLens-256K Evaluation Notes Have Moved";
  const script = 'window.location.replace("./benchmarks/memlens" + window.location.hash);';
  await writeFile(path.join(outputDir, destination), [
    "---",
    `title: ${title}`,
    "sidebar: false",
    "head:",
    "  - [meta, {name: robots, content: noindex}]",
    `  - [script, {}, ${JSON.stringify(script)}]`,
    "---",
    "",
    `# ${title}`,
    "",
    "[MemLens-256K](./benchmarks/memlens.md)",
    "",
  ].join("\n"));
  sourceMap[destination] = "github-pages/scripts/generate-content.mjs";
}

const archiveRevision = "0f2f673494a5f601462ae470d065e9597e56e9d8";
for (const [destination, source] of archivedBenchmarks) {
  const url = `https://github.com/agentscope-ai/ReMe/blob/${archiveRevision}/${source}`;
  const script = `window.location.replace(${JSON.stringify(url)} + window.location.hash);`;
  const file = path.join(outputDir, destination);
  await mkdir(path.dirname(file), { recursive: true });
  await writeFile(file, [
    "---",
    "sidebar: false",
    "head:",
    "  - [meta, {name: robots, content: noindex}]",
    `  - [script, {}, ${JSON.stringify(script)}]`,
    "---",
    "",
    `[\`${source}\`](${url})`,
    "",
  ].join("\n"));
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

const redirects = {
  "reference/cli": "integration", services: "integration", auto_memory: "memory",
  proactive_runtime: "reminder", plugin_development: "plugins/", plugin_management: "plugins/",
  memory_as_file: "file_system", docker: "deployment", "reme-blog": "blog/",
};

const baseConfig = await loadConfig(path.join(repoDir, "reme/builtin/config/file_system.yaml"));
const defaultConfig = await loadConfig(path.join(repoDir, "reme/builtin/config/default.yaml"));
for (const language of ["zh", "en"]) {
  const destination = path.join(outputDir, language, "reference", "jobs.md");
  await mkdir(path.dirname(destination), { recursive: true });
  await buildSkills(language);
  for (const [from, to] of Object.entries(redirects)) {
    const target = `/${language}/${to}`;
    const relative = path.posix.relative(path.posix.dirname(from), to) + (to.endsWith("/") ? "/" : "");
    const script = `window.location.replace('${relative}' + location.search + location.hash)`;
    await writeFile(path.join(outputDir, language, from + ".md"), [
      "---", `redirect: ${target}`, "sidebar: false", "head:",
      "  - [meta, {name: robots, content: noindex}]",
      `  - [script, {}, ${JSON.stringify(script)}]`, "---", "", `[ReMe](${target})`, "",
    ].join("\n"));
  }
  await writeFile(destination, buildJobReference(defaultConfig, language, baseConfig.jobs));
  sourceMap[`${language}/reference/jobs.md`] = "reme/builtin/config/default.yaml";
}

await writeFile(path.join(outputDir, ".source-map.json"), `${JSON.stringify(sourceMap, null, 2)}\n`);
