import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parse as parseYaml } from "yaml";

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repoDir = path.resolve(siteDir, "..");
const outputDir = path.join(siteDir, ".generated", "site");

const externalDocuments = [
  ["zh/overview.md", "README_ZH.md"],
  ["en/overview.md", "README.md"],
  ["en/integrations/claude-code.md", "integrations/claude_code/README.md"],
  ["zh/integrations/claude-code.md", "integrations/claude_code/README_ZH.md"],
  ["en/integrations/codex.md", "integrations/codex/README.md"],
  ["zh/integrations/codex.md", "integrations/codex/README_ZH.md"],
  ["en/integrations/qoder.md", "integrations/qoder/README.md"],
  ["zh/integrations/qoder.md", "integrations/qoder/README_ZH.md"],
  ["en/integrations/zcode.md", "integrations/zcode/README.md"],
  ["zh/integrations/zcode.md", "integrations/zcode/README_ZH.md"],
  ["en/integrations/gemini-cli.md", "integrations/gemini_cli/README.md"],
  ["zh/integrations/gemini-cli.md", "integrations/gemini_cli/README_ZH.md"],
  ["en/integrations/hermes.md", "integrations/hermes_agent/README.md"],
  ["zh/integrations/dsh.md", "integrations/dsh/README_ZH.md"],
  ["en/integrations/dsh.md", "integrations/dsh/README.md"],
  ["zh/integrations/openclaw.md", "integrations/openclaw/README_ZH.md"],
  ["en/integrations/openclaw.md", "integrations/openclaw/README.md"],
  ["zh/plugins/daily-paper.md", "plugins/daily_paper/README_ZH.md"],
  ["en/plugins/daily-paper.md", "plugins/daily_paper/README.md"],
  ["zh/plugins/auto-fin.md", "plugins/auto-fin/README_ZH.md"],
  ["en/plugins/auto-fin.md", "plugins/auto-fin/README.md"],
  ["zh/plugins/lme.md", "plugins/lme/README_ZH.md"],
  ["en/plugins/lme.md", "plugins/lme/README.md"],
  ["zh/plugins/beam.md", "plugins/beam/README_ZH.md"],
  ["en/plugins/beam.md", "plugins/beam/README.md"],
  ["zh/plugins/home.md", "plugins/home/README.md"],
  ["en/plugins/home.md", "plugins/home/README.md"],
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
  "plugins/home/README.md": [
    ["(src/reme_home/evaluation/docker/README.md)", "(https://github.com/agentscope-ai/ReMe/blob/main/plugins/home/src/reme_home/evaluation/docker/README.md)"],
    ["(examples/prepare.yaml)", "(https://github.com/agentscope-ai/ReMe/blob/main/plugins/home/examples/prepare.yaml)"],
    ["(../../benchmark/beam/README.md#", "(../benchmarks/beam#"],
    ["(../../benchmark/longmemeval/README.md#", "(../benchmarks/longmemeval#"],
  ],
  "README.md": [
    ['href="./LICENSE"', 'href="https://github.com/agentscope-ai/ReMe/blob/main/LICENSE"'],
    ['href="./README.md"', 'href="/en/overview"'],
    ['href="./README_ZH.md"', 'href="/zh/overview"'],
    ['src="docs/figure/', 'src="../figure/'],
    ["(https://reme.agentscope.io/en/benchmarks/", "(/en/benchmarks/"],
    ["(docs/en/", "(./"],
  ],
  "README_ZH.md": [
    ['href="./LICENSE"', 'href="https://github.com/agentscope-ai/ReMe/blob/main/LICENSE"'],
    ['href="./README.md"', 'href="/en/overview"'],
    ['href="./README_ZH.md"', 'href="/zh/overview"'],
    ['src="docs/figure/', 'src="../figure/'],
    ["(https://reme.agentscope.io/zh/benchmarks/", "(/zh/benchmarks/"],
    ["(docs/zh/", "(./"],
  ],
  "integrations/claude_code/README.md": [
    ["(./README_ZH.md)", "(/zh/integrations/claude-code)"],
  ],
  "integrations/claude_code/README_ZH.md": [
    ["(./README.md)", "(/en/integrations/claude-code)"],
  ],
  "integrations/codex/README.md": [
    ["(./README_ZH.md)", "(/zh/integrations/codex)"],
    ["(../../docs/en/configuration.md)", "(/en/configuration)"],
    ["(./figures/README.md)", "(https://github.com/agentscope-ai/ReMe/blob/main/integrations/codex/figures/README.md)"],
    ["(./figures/", "(/figures/codex/"],
  ],
  "integrations/codex/README_ZH.md": [
    ["(./README.md)", "(/en/integrations/codex)"],
    ["(../../docs/zh/configuration.md)", "(/zh/configuration)"],
    ["(./figures/README.md)", "(https://github.com/agentscope-ai/ReMe/blob/main/integrations/codex/figures/README.md)"],
    ["(./figures/", "(/figures/codex/"],
  ],
  "integrations/qoder/README.md": [
    ["(./README_ZH.md)", "(/zh/integrations/qoder)"],
  ],
  "integrations/qoder/README_ZH.md": [
    ["(./README.md)", "(/en/integrations/qoder)"],
  ],
  "integrations/zcode/README.md": [
    ["(./README_ZH.md)", "(/zh/integrations/zcode)"],
  ],
  "integrations/zcode/README_ZH.md": [
    ["(./README.md)", "(/en/integrations/zcode)"],
  ],
  "integrations/gemini_cli/README.md": [
    ["(./reme/config.example.json)", "(https://github.com/agentscope-ai/ReMe/blob/main/integrations/gemini_cli/reme/config.example.json)"],
    ["(./README_ZH.md)", "(/zh/integrations/gemini-cli)"],
  ],
  "integrations/gemini_cli/README_ZH.md": [
    ["(./reme/config.example.json)", "(https://github.com/agentscope-ai/ReMe/blob/main/integrations/gemini_cli/reme/config.example.json)"],
    ["(./README.md)", "(/en/integrations/gemini-cli)"],
  ],
  "integrations/dsh/README.md": [
    ["(./README_ZH.md)", "(/zh/integrations/dsh)"],
    ["(./figures/", "(/figures/dsh/"],
  ],
  "integrations/dsh/README_ZH.md": [
    ["(./figures/", "(/figures/dsh/"],
  ],
  "integrations/openclaw/README.md": [
    ["(./README_ZH.md)", "(/zh/integrations/openclaw)"],
    ["(./figures/", "(/figures/openclaw/"],
  ],
  "integrations/openclaw/README_ZH.md": [
    ["(./README.md)", "(/en/integrations/openclaw)"],
    ["(./figures/", "(/figures/openclaw/"],
  ],
  "integrations/hermes_agent/README.md": [
    ["(README_ZH.md)", "(/zh/integrations/hermes)"],
    ["(figures/", "(/figures/hermes/"],
  ],
};

const externalDocumentPreambles = {
  "README.md": "---\ntitle: ReMe Overview\ndescription: Use Linux-style commands and Python CodeAct to work with agent memory in local files or a database.\n---\n\n",
  "README_ZH.md": "---\ntitle: ReMe 项目介绍\ndescription: Agent 用熟悉的 Linux 命令和 Python CodeAct 操作记忆，应用选择把文件存到本地目录或数据库。\n---\n\n",
};

const groupNames = {
  zh: { system: "系统与诊断", retrieval: "检索与图谱", files: "文件操作", agent: "智能体与会话" },
  en: { system: "System and diagnostics", retrieval: "Retrieval and graph", files: "File operations", agent: "Agents and sessions" },
};

function jobGroup(name, job) {
  if (job.steps?.some((step) => step.file_system)) return "files";
  if (["search", "list_tags", "traverse", "dashscope_search"].includes(name)) return "retrieval";
  if (["chat", "session_read", "session_status", "list_context", "manage_agent", "list_projects", "manage_reminder"].includes(name)) return "agent";
  return "system";
}

function cliExamples(name, job, aliases) {
  if (name === "list_context") return ["reme list_context type=session"];
  if (name === "list_projects") return ["reme list_projects"];
  if (["manage_agent", "manage_reminder"].includes(name)) return [`reme ${name} action=list`];
  if (name === "view_image") return ["reme view_image path=remefs://daily/board.png"];
  if (name === "shell") return ['reme shell cmd="cat remefs://daily/plan.md"'];
  if (name === "apply_patch") return ["reme apply_patch < changes.patch"];
  if (name === "python") return [`reme python code="print(reme.ls('remefs://daily'))"`];
  if (name === "search") return ['reme search query="TODO" limit=5'];
  // Transfers read a local path on the client and use a dedicated HTTP transport.
  if (name === "upload") return ['reme upload local_path="$PWD/plan.md" remefs_path=remefs://daily/plan.md'];
  if (name === "download") return ['reme download remefs_path=remefs://daily/plan.md local_path="$PWD/copy.md"'];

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

function buildJobReference(config, coreJobs, language) {
  const isZh = language === "zh";
  const jobs = Object.entries(config.jobs || {}).filter(
    ([, job]) => job.enable_serve !== false && !["background", "cron"].includes(job.backend),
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
      ? "先运行 `reme help` 查看当前服务的命令。下面的 CLI 示例使用默认 HTTP 服务。需要 MCP 时，使用示例下方列出的工具名。本页根据 `file_system.yaml`、`default.yaml` 和 `studio.yaml` 生成。"
      : "Run `reme help` to list commands on your service. The CLI examples use the default HTTP service. For MCP, use the tool name below each applicable example. This page is generated from `file_system.yaml`, `default.yaml` and `studio.yaml`.",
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
      lines.push(`### \`${name}\``, "", markdownCell(job.description || ""), "");
      if (!Object.hasOwn(coreJobs, name)) {
        const command = "reme start config=studio" + (job.enabled === false ? ` jobs.${name}.enabled=true` : "");
        lines.push(isZh ? `启动扩展服务用 \`${command}\`。` : `Start the Studio backend with \`${command}\`.`, "");
      }
      if (job.enable_tool === false && !Object.hasOwn(coreJobs, name)) {
        lines.push("Studio · `POST /" + name + "`", "");
      } else {
        lines.push("```bash", ...cliExamples(name, job, config.service?.cli_aliases || {}), "```", "");
      }
      if (job.backend !== "stream" && job.enable_serve !== false && job.enable_tool !== false) {
        lines.push("MCP · `reme_" + name + "`", "");
      }
      if (name === "upload" || name === "download") {
        properties.local_path = { type: "string", description: isZh ? "Agent 本机绝对路径" : "Absolute path on the agent machine" };
        properties.overwrite = { type: "boolean", default: false, description: isZh ? "允许替换不同内容" : "Replace different content" };
        required.add("local_path");
        lines.push(
          isZh
            ? "下表适用于 CLI 和[本地 MCP](../services.md#file-transfers)。HTTP 只传输文件内容和工作区地址。"
            : "The table covers CLI and [local MCP](../services.md#file-transfers). HTTP streams the file contents using the workspace URI.",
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
await cp(path.join(siteDir, "public", "ecosystem"), path.join(outputDir, "public", "ecosystem"), {
  recursive: true,
});
await cp(path.join(repoDir, "docs/figure/reme-icon.svg"), path.join(outputDir, "public", "reme-icon.svg"));
await cp(path.join(repoDir, "docs/figure/reme-logo-fashion.svg"), path.join(outputDir, "public", "reme-logo.svg"));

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

await cp(path.join(repoDir, "benchmark/memlens/docs/figure"), path.join(outputDir, "public/figures/benchmarks/memlens"), {
  recursive: true,
});

await cp(path.join(repoDir, "integrations/codex/figures"), path.join(outputDir, "public/figures/codex"), {
  recursive: true,
  filter: (source) => !source.endsWith(".md"),
});
await cp(path.join(repoDir, "integrations/dsh/figures"), path.join(outputDir, "public/figures/dsh"), {
  recursive: true,
});
await cp(path.join(repoDir, "integrations/openclaw/figures"), path.join(outputDir, "public/figures/openclaw"), {
  recursive: true,
});
await cp(path.join(repoDir, "integrations/hermes_agent/figures"), path.join(outputDir, "public/figures/hermes"), {
  recursive: true,
});

for (const language of ["zh", "en"]) {
  await cp(
    path.join(repoDir, "benchmark/toolmemory/gitcha.png"),
    path.join(outputDir, language, "benchmarks", "gitcha.png"),
  );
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

const studioConfig = await loadConfig(path.join(repoDir, "reme/builtin/config/studio.yaml"));
const defaultConfig = await loadConfig(path.join(repoDir, "reme/builtin/config/default.yaml"));
for (const language of ["zh", "en"]) {
  const destination = path.join(outputDir, language, "reference", "jobs.md");
  await mkdir(path.dirname(destination), { recursive: true });
  await writeFile(destination, buildJobReference(studioConfig, defaultConfig.jobs, language));
  sourceMap[`${language}/reference/jobs.md`] = "reme/builtin/config/default.yaml";
}

await writeFile(path.join(outputDir, ".source-map.json"), `${JSON.stringify(sourceMap, null, 2)}\n`);
