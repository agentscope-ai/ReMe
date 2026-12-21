import { readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { parse } from "yaml";

const plugin = "plugins/auto-finance/src/reme_auto_finance";

export function localizedParameters(schema, lang) {
  if (typeof schema === "boolean") return schema;
  const { description_zh, ...result } = schema;
  if (lang === "zh" && description_zh) result.description = description_zh;
  if (schema.properties) {
    result.properties = Object.fromEntries(Object.entries(schema.properties)
      .map(([key, field]) => [key, localizedParameters(field, lang)]));
  }
  for (const key of ["allOf", "anyOf", "oneOf", "prefixItems"]) {
    if (schema[key]) result[key] = schema[key].map(field => localizedParameters(field, lang));
  }
  for (const key of ["items", "if", "then", "else", "not", "additionalProperties"]) {
    if (schema[key] && typeof schema[key] === "object") result[key] = localizedParameters(schema[key], lang);
  }
  return result;
}

// Keep the same flag selection and substitution as PromptHandler.prompt_format.
export function formatPrompt(template, flags) {
  return template.split("\n").flatMap(line => {
    const flag = line.match(/^\[(\w+)\]/);
    if (!flag) return [line];
    return flags.includes(flag[1]) ? [line.slice(flag[0].length).trimStart()] : [];
  }).join("\n").trim();
}

export async function agentReference(root, lang, skillNames, defaults) {
  const zh = lang === "zh";
  const t = (cn, en) => zh ? cn : en;
  const yaml = async file => parse(await readFile(path.join(root, file), "utf8"));
  const [wrapper, base, finance, manifest] = await Promise.all([
    "reme/components/agent/agent_wrapper/base.yaml", "reme/components/context_agent/base.yaml",
    `${plugin}/agent.yaml`, `${plugin}/plugin.yaml`,
  ].map(yaml));
  const local = (data, key) => (data[`${key}_${lang}`] ?? data[key]).trim();
  const descriptions = {};
  for (const folder of ["file_system", "inbox"]) {
    const dir = "reme/steps/" + folder;
    for (const file of await readdir(path.join(root, dir))) {
      if (file.endsWith(".yaml")) Object.assign(descriptions, await yaml(dir + "/" + file));
    }
  }
  const system = local(wrapper, "base_instructions");
  const skills = {};
  for (const name of skillNames) {
    const file = `reme/builtin/skills/${name}${zh ? "_zh" : ""}/SKILL.md`;
    const source = (await readFile(path.join(root, file), "utf8")).replaceAll("\r\n", "\n");
    const end = source.indexOf("\n---\n");
    if (!source.startsWith("---\n") || end < 0) throw new Error(`Missing front matter in ${file}`);
    skills[name] = { description: parse(source.slice(4, end)).description, body: source.slice(end + 5).trim() };
  }

  const examples = {
    auto_memory: [t("会话交接", "Session handoff"), "auto_memory/codex/mail-42"],
    "auto-project": [t("项目约定与进展", "Project conventions and progress"), "project/mailer"],
    "auto-dream": [t("长期偏好与提醒", "Lasting preferences and reminders"), "global"],
    "auto-finance": [t("金融观察 · 可选插件", "Market watch · optional plugin"), "global/finance"],
  };
  const agents = {};
  const tools = {};
  const extra = manifest.application_defaults.components;
  const configs = { ...defaults.components.context_agent, ...extra.context_agent };
  const inboxes = { ...defaults.components.inbox, ...extra.inbox };
  for (const [name, config] of Object.entries(configs)) {
    if (!examples[name]) throw new Error(`Add a prompt example for ${name}`);
    const [purpose, directory] = examples[name];
    const target = `remefs://${directory}/OVERVIEW.md`;
    const isFinance = name === "auto-finance";
    const kind = config.topic_name ? (config.topic_name === "global" ? "global" : "topic")
      : config.backend === "project" ? "project" : "session";
    const flags = [inboxes[name].backend === "harness" ? "harness" : "messages"];
    if (kind !== "topic") flags.push(kind === "global" ? "profile" : kind);
    const source = isFinance ? { ...base, ...finance } : base;
    const taskKey = "task_" + kind;
    const task = local(source, taskKey);
    const template = local(source, "batch_instructions");
    const batch = formatPrompt(template, flags).replaceAll("{path}", target);
    const names = [...new Set(config.skills)];
    const bodies = names.map(skill => {
      if (!skills[skill]) throw new Error(`Unknown Skill ${skill} in ${name}`);
      return skills[skill].body;
    });
    const query = isFinance
      ? [...bodies, batch + "\n当前北京时间 2026-06-01T12:30:00+08:00。", "# 本轮任务（优先遵守）\n" + task].join("\n\n")
      : [task, ...bodies, batch].filter(Boolean).join("\n\n");
    const order = isFinance ? [...names, "Batch", t("北京时间", "Beijing time"), taskKey] : [taskKey, ...names, "Batch"];
    // AgentScope passes the names in the system prompt and the schemas separately.
    const tools = [...new Set(config.job_tools)];
    const toolNames = tools.map(job => job.startsWith("reme_") ? job : "reme_" + job);
    const grants = t("本轮可用的 ReMe 工具", "ReMe tools available this turn") + "\n" +
      (toolNames.join(", ") || t("无", "None"));
    const role = defaults.components.agent_wrapper[config.agent_wrapper].system_prompt;
    const instructions = [system, skills.reme.body, grants, role].filter(Boolean).join("\n\n");
    agents[name] = {
      purpose, target, order, flags, taskKey, task, query, batch, template, skills: names, tools, system: instructions,
    };
  }

  // Include private batch tools as well as ordinary tools that no Context Agent binds.
  const bound = new Set(Object.values(agents).flatMap(agent => agent.tools));
  for (const [name, job] of Object.entries(defaults.jobs)) {
    const exposure = job.exposure ?? (job.backend === "cron" ? "internal" : "tool");
    const published = exposure === "tool" && (!defaults.service.jobs || defaults.service.jobs.includes(name));
    if (!published && !bound.has(name)) continue;
    if (job.enabled === false || ["background", "stream"].includes(job.backend)) continue;
    const dynamic = !job.description;
    const description = dynamic ? local(descriptions, name + "_description") : local(job, "description");
    const parameters = localizedParameters(job.parameters ?? {}, lang);
    const access = !published ? "batch" : ["upload", "download"].includes(name) ? "local" : "public";
    // Mirror TransferRequest on the client. The HTTP Job only sees the workspace side.
    if (access === "local") {
      parameters.required = ["local_path", "remefs_path"];
      parameters.properties = {
        local_path: {
          type: "string", minLength: 1,
          description: t(
            "Agent 本机文件或目录的绝对路径。路径中不能包含符号链接或 .. 路径段。",
            "Absolute file or directory path on the agent machine. Avoid symlinks and .. components.",
          ),
        },
        remefs_path: {
          ...parameters.properties.remefs_path,
          description: t("ReMe 中的完整文件或目录 URI。", "Full file or directory URI in ReMe."),
        },
        overwrite: {
          type: "boolean", default: false,
          description: t("允许替换目标位置内容不同的文件。", "Allow replacing different files at the destination."),
        },
      };
    }
    tools[name] = { dynamic, access, description, parameters };
  }
  for (const name of bound) {
    if (!tools[name]) throw new Error("Missing tool definition for " + name);
  }
  return { agents, skills, tools };
}

// Keep the searchable Markdown and per-page llms.txt useful without JavaScript.
export function referenceMarkdown(data, lang, kind) {
  const zh = lang === "zh";
  const title = kind === "skill" ? (zh ? "内置 Skills" : "Built-in Skills")
    : (zh ? "提示词" : "Prompts");
  const lines = ["---", "layout: AgentExplorer", "aside: false",
    "title: " + title, "initialView: " + kind, "---", "", "# " + title, ""];
  const block = body => lines.push("~~~~text", body, "~~~~", "");
  if (kind === "skill") {
    for (const [name, skill] of Object.entries(data.skills)) {
      lines.push(`## ${name}`, "", skill.description, "");
      block(skill.body);
    }
  } else {
    for (const [name, agent] of Object.entries(data.agents)) {
      lines.push(`## ${name}`, "", agent.purpose, "", "Skills · " + agent.skills.join(", "), "",
        "Tools · " + agent.tools.join(", "), "", "### System Prompt", "");
      block(agent.system);
      lines.push("### User Query", "", agent.order.join(" → "), "");
      block(agent.query);
    }
    for (const [name, tool] of Object.entries(data.tools)) {
      const label = tool.dynamic ? (zh ? "动态描述 · Step 原始模板" : "Dynamic description · Raw Step template")
        : (zh ? "静态描述 · Job 配置" : "Static description · Job configuration");
      lines.push("## " + name, "", label, "");
      block(tool.description);
      lines.push(zh ? "### 工具参数" : "### Tool parameters", "");
      block(JSON.stringify(tool.parameters, null, 2));
    }
  }
  return lines.join("\n");
}
