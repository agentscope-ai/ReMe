import { readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { parse } from "yaml";

const plugin = "plugins/auto-finance/src/reme_auto_finance";

function primaryLanguage(lang) {
  const code = lang.trim().toLowerCase().split(/[-_]/, 1)[0];
  return /^[a-z]{2,8}$/.test(code) ? code : "";
}

export function localizedText(data, key, lang) {
  const code = primaryLanguage(lang);
  const value = code && data[`${key}_${code}`];
  return (typeof value === "string" && value.trim()) || data[key];
}

export function localizedParameters(schema, lang) {
  if (typeof schema === "boolean") return schema;
  const result = { ...schema };
  for (const key of Object.keys(result)) {
    if (key.startsWith("description_")) delete result[key];
  }
  const description = localizedText(schema, "description", lang);
  if (description !== undefined) result.description = description;
  for (const key of ["properties", "patternProperties", "$defs", "definitions", "dependentSchemas"]) {
    if (schema[key]) result[key] = Object.fromEntries(Object.entries(schema[key])
      .map(([name, field]) => [name, localizedParameters(field, lang)]));
  }
  for (const key of ["allOf", "anyOf", "oneOf", "prefixItems"]) {
    if (schema[key]) result[key] = schema[key].map(field => localizedParameters(field, lang));
  }
  for (const key of ["items", "contains", "additionalProperties", "if", "then", "else", "not",
    "propertyNames", "unevaluatedItems", "unevaluatedProperties", "contentSchema"]) {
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
  lang = primaryLanguage(lang);
  const zh = lang === "zh";
  const t = (cn, en) => zh ? cn : en;
  const yaml = async file => parse(await readFile(path.join(root, file), "utf8"));
  const [wrapper, manifest, transfer] = await Promise.all([
    "reme/components/agent/agent_wrapper/base.yaml",
    `${plugin}/plugin.yaml`, "reme/components/client/transfer.yaml",
  ].map(yaml));
  const local = (data, key) => localizedText(data, key, lang).trim();
  const descriptions = {};
  for (const folder of ["file_system", "inbox"]) {
    const dir = "reme/steps/" + folder;
    for (const file of await readdir(path.join(root, dir))) {
      if (file.endsWith(".yaml")) Object.assign(descriptions, await yaml(dir + "/" + file));
    }
  }
  const basePrompt = local(wrapper, "base_system_prompt");
  const skills = {};
  for (const name of skillNames) {
    const file = `reme/builtin/skills/${name}/SKILL.md`;
    const localized = `reme/builtin/skills/${name}_${lang}/SKILL.md`;
    const content = await readFile(path.join(root, localized), "utf8").catch(error => {
      if (error.code !== "ENOENT") throw error;
      return readFile(path.join(root, file), "utf8");
    });
    const source = content.replaceAll("\r\n", "\n");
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
  for (const [name, config] of Object.entries(configs)) {
    if (!examples[name]) throw new Error(`Add a prompt example for ${name}`);
    const [purpose, directory] = examples[name];
    const target = `remefs://${directory}/OVERVIEW.md`;
    const file = name === "auto-finance" ? `${plugin}/agent.yaml` : `reme/components/context_agent/${config.backend}.yaml`;
    const template = local(await yaml(file), "task");
    const values = { path: target, current_time: "2026-06-01T12:30:00+08:00" };
    const query = template.replace(/\{(path|current_time)\}/g, (_, key) => values[key]);
    const names = [...new Set(config.skills)];
    const bodies = names.map(skill => {
      if (!skills[skill]) throw new Error(`Unknown Skill ${skill} in ${name}`);
      return skills[skill].body;
    });
    const prompt = defaults.components.agent_wrapper[config.agent_wrapper].base_system_prompt ?? basePrompt;
    const system = [prompt, ...bodies].filter(Boolean).join("\n\n");
    agents[name] = { purpose, target, system, query, template, skills: names, tools: config.job_tools };
  }

  // Include private batch tools as well as ordinary tools that no Context Agent binds.
  const bound = new Set(Object.values(agents).flatMap(agent => agent.tools));
  for (const [name, job] of Object.entries(defaults.jobs)) {
    const exposure = job.exposure ?? (job.backend === "cron" ? "internal" : "tool");
    const published = exposure === "tool" && (!defaults.service.jobs || defaults.service.jobs.includes(name));
    if (!published && !bound.has(name)) continue;
    if (job.enabled === false || ["background", "stream"].includes(job.backend)) continue;
    const configured = localizedText(job, "description", lang);
    const dynamic = !configured;
    const description = dynamic ? local(descriptions, name + "_description") : configured.trim();
    const parameters = localizedParameters(job.parameters ?? {}, lang);
    const access = !published ? "batch" : ["upload", "download"].includes(name) ? "local" : "public";
    // Mirror TransferRequest on the client. The HTTP Job only sees the workspace side.
    if (access === "local") {
      parameters.required = ["local_path", "remefs_path"];
      parameters.properties = {
        local_path: {
          type: "string", minLength: 1,
          description: local(transfer, "local_path_description"),
        },
        remefs_path: {
          ...parameters.properties.remefs_path,
          description: local(transfer, "remefs_path_description"),
        },
        overwrite: {
          type: "boolean", default: false,
          description: local(transfer, "overwrite_description"),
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
      lines.push("### User Query", "");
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
