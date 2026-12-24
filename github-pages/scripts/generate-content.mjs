import { cp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { codeToTokens } from "shiki";
import { parse as parseYaml } from "yaml";
import { defaultLanguage, format, languages, messages, validateMessages } from "../../docs/.vitepress/i18n/index.mjs";
import { agentReference, localizedParameters, localizedText, mergeConfig, referenceMarkdown } from "./agent-reference.mjs";

validateMessages(messages);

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
  ['href="./README.md"', 'href="/en/developers/overview"'],
  ['href="./README_ZH.md"', 'href="/zh/developers/overview"'],
  // The README uses raw HTML, so its diagram bypasses the Markdown image rule.
  ['<img src="docs/figure/reme-overview-animated.svg"', '<img data-diagram src="../figure/reme-overview-animated.svg"'],
  ['src="docs/figure/', 'src="../figure/'],
  ["(https://reme.agentscope.io/", "(/"],
  ["(benchmark/performance/README_ZH.md", "(/zh/performance"],
  ["(benchmark/performance/README.md", "(/en/performance"],
  ["(benchmark/", "(https://github.com/agentscope-ai/ReMe/blob/main/benchmark/"],
  ["(reme/builtin/skills/", "(https://github.com/agentscope-ai/ReMe/blob/main/reme/builtin/skills/"],
];

// Job API and Tool use the same categories, but each has its own visibility rules.
const jobGroups = [
  { id: "files", expanded: true, names: ["shell", "python", "apply_patch", "view_image", "upload", "download", "list_frontmatter", "update_frontmatter"] },
  { id: "retrieval", names: ["search", "list_tags", "traverse"] },
  { id: "agent", names: ["read_inbox", "list_context", "manage_agent", "manage_reminder"] },
  { id: "system", names: ["health_check", "help", "version"] },
];

function groupJobs(names, language) {
  const labels = messages[language].jobGroups;
  const remaining = new Set(names);
  const groups = [];
  for (const group of jobGroups) {
    const members = group.names.filter(name => remaining.delete(name));
    if (members.length) groups.push({ id: group.id, text: labels[group.id], names: members, expanded: group.expanded });
  }
  if (remaining.size) groups.push({ text: labels.other, names: [...remaining] });
  return groups;
}

function cliExamples(name, job, aliases) {
  if (name === "help") return ["reme help", "reme help job=shell"];
  if (name === "list_frontmatter") return [
    "reme list_frontmatter path=remefs://project/mailer",
    "reme list_frontmatter path=remefs://project/mailer/mon.md",
  ];
  if (name === "update_frontmatter") return ["reme update_frontmatter path=remefs://project/mail-practice/draft.md key=status value=reviewed"];
  if (name === "list_tags") return ["reme list_tags path=remefs://project/mail-tags order_by=file_count order=desc page_size=5"];
  if (name === "traverse") return ["reme traverse path=remefs://project/mailer/tue.md direction=backward depth=1"];
  if (name === "list_context") return [
    "reme list_context type=session limit=3",
    "reme list_context type=session harness=demo session_id=mail-42",
    "reme list_context type=global",
    "reme list_context type=project project_name=mailer",
  ];
  if (name === "manage_agent") return [
    "reme manage_agent action=list",
    "reme manage_agent action=list_projects",
    "reme manage_agent action=get_task agent_name=auto_memory",
  ];
  if (name === "manage_reminder") return [
    "reme manage_reminder action=list",
    "reme manage_reminder action=list status=all",
    "reme manage_reminder action=list status=pending",
  ];
  if (name === "view_image") return ["reme view_image path=remefs://project/mailer/board.png"];
  if (name === "shell") return ['reme shell cmd="cat remefs://project/mailer/tue.md"'];
  if (name === "apply_patch") return [
    "reme apply_patch <<'PATCH'",
    "*** Begin Patch",
    "*** Update File: remefs://project/mail-practice/draft.md",
    "@@",
    " Mail 42 arrived twice.",
    "-TODO check the server log",
    "+DONE server accepted mail 42 before timeout",
    "*** End Patch",
    "PATCH",
  ];
  if (name === "python") return [`reme python code="print(reme.cat('remefs://project/mailer/mon.md').splitlines())"`];
  if (name === "search") return ['reme search query="mail accepted" path=remefs://project/mailer limit=1 context_lines=0'];
  // Transfers read a local path on the client and use a dedicated HTTP transport.
  if (name === "upload") return ['reme upload local_path="$(pwd -P)/plan.md" remefs_path=remefs://project/mailer/plan.md'];
  if (name === "download") return ['reme download remefs_path=remefs://project/mailer/plan.md local_path="$(pwd -P)/copy.md"'];

  const actions = Object.keys(aliases).filter((action) => aliases[action] === name);
  if (Object.keys(job.parameters?.properties || {}).length) throw new Error(`Missing CLI example for ${name}`);
  return (actions.length ? actions : [name]).map((action) => `reme ${action}`);
}

// Keep type expressions in the same notation across languages.
function typeLabel(schema = {}) {
  const choices = schema.oneOf || schema.anyOf;
  if (choices) return choices.map(typeLabel).join(" or ");
  if (schema.enum) return schema.enum.join(" / ");
  if (schema.const !== undefined) return String(schema.const);
  if (schema.type === "array") return `${typeLabel(schema.items || {})}[]`;
  return schema.type || "any";
}

// These are the action-dependent requirements used by the built-in Job schemas.
function requirement(name, parameters, labels) {
  if (parameters.required?.includes(name)) return labels.yes;
  const requirements = [];
  for (const rule of parameters.allOf || []) {
    const action = rule.if?.properties?.action;
    if (!action) continue;
    const actions = (action.enum || [action.const]).map((value) => "`" + value + "`").join(" / ");
    if (rule.then?.required?.includes(name)) requirements.push(actions);
    if (rule.else?.required?.includes(name)) requirements.push(format(labels.except, { actions }));
    if (rule.then?.oneOf?.some(option => option.required?.includes(name))) {
      requirements.push(format(labels.exclusive, { actions }));
    }
  }
  if (requirements.length) return requirements.join(labels.separator);
  if (parameters.anyOf?.some((option) => option.required?.includes(name))) return labels.oneOf;
  return labels.no;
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

function buildJobReference(config, language, baseJobs, tools, guide) {
  const { jobs: labels, common, parameters: fields } = messages[language];
  const columns = [labels.parameter, common.type, fields.status.required, common.defaultValue, common.description];
  const allowed = config.service?.jobs;
  const jobs = Object.keys(config.jobs || {}).filter(name => {
    const job = config.jobs[name];
    if (allowed && !allowed.includes(name)) return false;
    if (job.enabled === false || job.backend === "background") return false;
    return (job.exposure ?? (job.backend === "cron" ? "internal" : "tool")) !== "internal";
  });
  const lines = [
    "---", `title: ${labels.title}`, `description: ${labels.description}`, "---", "",
    `# ${labels.title}`, "", guide, "", labels.visibility, "",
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
      // Use the same formatted panel as the explorer for a public call.
      const panels = tool?.panels;
      const summary = panels
        ? (panels.description ?? panels.recipient).source
        : localizedText(job, "description", language);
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
      if (name === "upload" || name === "download") lines.push(labels.transfer, "");
      if (!Object.keys(properties).length) {
        lines.push(labels.empty, "");
        continue;
      }
      if (labels.guides[name]) lines.push(labels.guides[name], "");
      lines.push(`| ${columns.join(" | ")} |`, "|---|---|---:|---|---|");
      for (const [parameter, schema] of Object.entries(properties)) {
        lines.push(
          `| \`${parameter}\` | \`${markdownCell(typeLabel(schema))}\` | ${requirement(parameter, parameters, labels)} | ${markdownCell(schema.default)} | ${parameterNotes(schema)} |`,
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
  if (destination.endsWith("/overview.md")) {
    const [lang] = destination.split("/");
    const { title, description } = messages[lang].overview;
    for (const [from, to] of overviewRewrites) content = content.replaceAll(from, to);
    const header = `---\ntitle: ${title}\ndescription: ${description}\n---\n\n`;
    content = header + content.replaceAll(`(docs/${lang}/`, "(./");
  }
  await writeFile(destinationPath, content);
  sourceMap[destination] = source;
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
  .map((entry) => entry.name)
  .sort();

// The two tutorials and the interactive home page share the same runnable examples.
async function projectExamples(lang) {
  const tutorial = await readFile(path.join(outputDir, lang, "quick_start.md"), "utf8");
  const installation = await readFile(path.join(outputDir, lang, "installation.md"), "utf8");
  const start = installation.match(/^```bash \[Local\]\n([\s\S]*?)\n```$/m)?.[1];
  const notes = tutorial.split("{#notes}")[1]?.match(/^```bash\n([\s\S]*?)\n```$/m)?.[1];
  if (!start || !notes) throw new Error(`Missing local demo setup in ${lang}`);
  // Only marked examples belong on the homepage. Other commands may also show their output.
  const examples = tutorial.split("<!-- home-demo -->").slice(1).map((section) => {
    const blocks = [...section.matchAll(/^```(bash|text)\n([\s\S]*?)\n```$/gm)];
    if (blocks[0]?.[1] !== "bash" || blocks[1]?.[1] !== "text") {
      throw new Error(`Missing homepage command or output in ${lang}/quick_start.md`);
    }
    return { command: blocks[0][2], output: blocks[1][2] };
  });
  return { start, notes, examples };
}

const project = await projectExamples(defaultLanguage);
for (const lang of languages) {
  if (lang === defaultLanguage) continue;
  if (project.examples.length !== 3 || JSON.stringify(project) !== JSON.stringify(await projectExamples(lang))) {
    throw new Error("Keep demo setup, commands and output in sync across languages.");
  }
}
const { start, notes, examples } = project;
await writeFile(path.join(outputDir, ".vitepress", "project-setup.json"), JSON.stringify({ start, notes }));
// Highlight only the script body. A shell grammar treats a quoted heredoc as one string.
const demos = await Promise.all(examples.map(async (example) => {
  const lines = example.command.split("\n");
  const lang = lines[0].startsWith("reme python ") ? "python" : "shellscript";
  const { tokens } = await codeToTokens(lines.slice(1, -1).join("\n"), { lang, theme: "github-dark" });
  const parts = [{ content: lines[0] + "\n" }];
  for (const line of tokens) {
    for (const { content, color } of line) parts.push({ content, color });
    parts.push({ content: "\n" });
  }
  parts.push({ content: lines.at(-1) });
  return { ...example, parts };
}));
await writeFile(path.join(outputDir, ".vitepress", "project-demo.json"), JSON.stringify(demos, null, 2));

const baseConfig = await loadConfig(path.join(repoDir, "reme/builtin/config/file_system.yaml"));
const defaultConfig = await loadConfig(path.join(repoDir, "reme/builtin/config/default.yaml"));
for (const language of languages) {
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
  const guide = await readFile(path.join(repoDir, "docs", language, "reference/jobs.md"), "utf8");
  await writeFile(destination, buildJobReference(defaultConfig, language, baseConfig.jobs, data.tools, guide.trim()));
  sourceMap[`${language}/reference/jobs.md`] = "reme/builtin/config/default.yaml";
}

await writeFile(path.join(outputDir, ".source-map.json"), `${JSON.stringify(sourceMap, null, 2)}\n`);
