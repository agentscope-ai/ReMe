import { readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { createMarkdownRenderer } from "vitepress";
import { parse } from "yaml";
import { messages } from "../../docs/.vitepress/i18n/index.mjs";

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

// Resolve each class in order so a child's default wins over a translated parent.
export function inheritedPrompt(sources, key, lang) {
  for (const source of sources) {
    const text = localizedText(source, key, lang);
    if (typeof text === "string") return text.trim();
  }
  throw new Error(`Missing agent prompt: ${key}`);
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

export function isExposedJob(job) {
  if (job.enabled === false || job.backend === "background") return false;
  return job.expose ?? (job.backend !== "cron");
}

export function jobParameters(job, lang, stepParameters = {}) {
  const parameters = localizedParameters(mergeConfig(stepParameters, job.parameters ?? {}), lang);
  for (const [key, value] of Object.entries(job.defaults ?? {})) {
    if (parameters.properties?.[key]) parameters.properties[key].default = value;
  }
  if (parameters.required) {
    parameters.required = parameters.required.filter(key => !Object.hasOwn(job.defaults ?? {}, key));
  }
  return parameters;
}

export function mergeConfig(base, update) {
  const result = { ...base };
  for (const [key, value] of Object.entries(update)) {
    const nested = value && typeof value === "object" && !Array.isArray(value);
    result[key] = nested ? mergeConfig(result[key] || {}, value) : value;
  }
  return result;
}

// Match PromptHandler.prompt_format before rendering the complete Markdown document.
export function formatPrompt(template, flags) {
  return template.split("\n").flatMap(line => {
    const flag = line.match(/^\[(\w+)\]/);
    if (!flag) return [line];
    return flags.includes(flag[1]) ? [line.slice(flag[0].length).trimStart()] : [];
  }).join("\n").trim();
}

export async function agentReference(root, lang, skillNames, defaults) {
  lang = primaryLanguage(lang);
  const { common, prompt } = messages[lang];
  const yaml = async file => parse(await readFile(path.join(root, file), "utf8"));
  const [wrapper, context, finance, manifest, transfer] = await Promise.all([
    "reme/components/agent/agent_wrapper/base.yaml",
    "reme/components/context_agent/base.yaml",
    `${plugin}/agent.yaml`,
    `${plugin}/plugin.yaml`, "reme/components/client/transfer.yaml",
  ].map(yaml));
  const local = (data, key) => localizedText(data, key, lang).trim();
  const stepDefinitions = {};
  for (const folder of ["file_system", "inbox", "context_agent"]) {
    const dir = "reme/steps/" + folder;
    for (const file of await readdir(path.join(root, dir))) {
      if (file.endsWith(".yaml")) Object.assign(stepDefinitions, await yaml(dir + "/" + file));
    }
  }
  // The explorer owns the URL fragment. Heading permalinks would change the selected entry.
  const markdown = await createMarkdownRenderer(root, {
    html: false, linkify: false, breaks: true, attrs: { disable: true }, anchor: { level: [] },
  });
  const panel = (label, source) => ({ label, source, html: markdown.render(source) });
  function toolPanels(description, dynamic) {
    // Python availability applies to both Shell access modes in the shipped preset.
    const flags = dynamic ? new Set(Array.from(description.matchAll(/^\[(\w+)\]/gm), m => m[1])) : new Set();
    if (!flags.size) return { description: panel(common.description, description) };
    const active = [];
    if (flags.delete("python") && defaults.jobs.python?.enabled !== false) active.push("python");
    const panels = {};
    for (const flag of flags) {
      if (!Object.hasOwn(prompt.flags, flag)) throw new Error(`Missing ${lang} label for [${flag}]`);
      panels[flag] = panel(prompt.flags[flag], formatPrompt(description, [flag, ...active]));
    }
    panels.template = panel(prompt.template, description);
    return panels;
  }
  const skills = {};
  for (const name of skillNames) {
    const file = `reme/builtin/skills/${name}/SKILL.md`;
    const localized = `reme/builtin/skills/${name}_${lang}/SKILL.md`;
    const source = await readFile(path.join(root, localized), "utf8").catch(error => {
      if (error.code !== "ENOENT") throw error;
      return readFile(path.join(root, file), "utf8");
    });
    const env = {};
    const html = markdown.render(source.replaceAll("\r\n", "\n"), env);
    if (!env.frontmatter.name) throw new Error("Missing Skill name in " + file);
    skills[name] = { source, frontmatter: env.frontmatter, html };
  }

  const targets = {
    auto_memory: "remefs://session/{harness}/{session_id}/SUMMARY.md",
    "auto-project": "remefs://project/{project_name}/SUMMARY.md",
    "auto-dream": "remefs://global/SUMMARY.md",
    "auto-finance": "remefs://plugin/auto-finance/SUMMARY.md",
  };
  const agents = {};
  const tools = {};
  const extra = manifest.application_defaults.components;
  const configs = { ...defaults.components.context_agent, ...extra.context_agent };
  for (const [name, config] of Object.entries(configs)) {
    const target = targets[name];
    const purpose = prompt.purpose[name];
    if (!target || !purpose) throw new Error(`Add a prompt target for ${name}`);
    const agentPrompts = name === "auto-finance"
      ? finance
      : await yaml(`reme/components/context_agent/${config.backend}.yaml`);
    if (typeof agentPrompts.task !== "string" || !agentPrompts.task.trim()) {
      throw new Error(`Missing default task for ${name}`);
    }
    const query = inheritedPrompt([agentPrompts], "task", lang);
    const names = [...new Set((config.skills ?? []).map(ref => ref.replace(/^builtin\//, "")))];
    const entries = names.map(skill => {
      if (!skills[skill]) throw new Error(`Unknown Skill ${skill} in ${name}`);
      const { name: id, description } = skills[skill].frontmatter;
      if (id !== skill || !description?.trim()) throw new Error(`Invalid Skill header for ${skill}`);
      return `- name: ${id}\n  description: ${description.trim().replace(/\s+/g, " ")}\n  path: remefs://skills/builtin/${id}/SKILL.md`;
    });
    const role = inheritedPrompt([agentPrompts, context], "system_prompt", lang);
    const system = [role, entries.length && local(wrapper, "skill_instructions"), ...entries].filter(Boolean).join("\n\n");
    const panels = Object.fromEntries(Object.entries({ query, system }).map(([key, source]) => [
      key, panel(prompt.agentTabs[key], source),
    ]));
    agents[name] = { purpose, target, panels, skills: names, tools: [...new Set(config.job_tools)] };
  }

  // Include private batch tools as well as ordinary tools that no Context Agent binds.
  const bound = new Set(Object.values(agents).flatMap(agent => agent.tools));
  for (const [name, job] of Object.entries(defaults.jobs)) {
    if (job.backend === "stream") continue;
    const published = isExposedJob(job) && (!defaults.service.jobs || defaults.service.jobs.includes(name));
    if (!published && !(name === "read_inbox" && job.enabled !== false && bound.has(name))) continue;
    const configured = localizedText(job, "description", lang);
    const dynamic = !configured;
    const description = dynamic ? local(stepDefinitions, name + "_description") : configured.trim();
    const parameters = jobParameters(job, lang, stepDefinitions[name + "_parameters"]);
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
    const panels = toolPanels(description, dynamic);
    if (name === "read_inbox" && panels.message) {
      panels.finance = panel(prompt.flags.finance, panels.message.source + "\n\n" + local(finance, "input_description"));
    }
    tools[name] = { dynamic, access, scopeNote: prompt.scopeNotes[name], panels, parameters };
  }
  for (const name of bound) {
    if (!tools[name]) throw new Error("Missing tool definition for " + name);
  }
  return { agents, skills, tools };
}

// Keep the searchable Markdown and per-page llms.txt useful without JavaScript.
export function referenceMarkdown(data, lang, kind) {
  const { prompt, nav, groups } = messages[lang];
  const title = kind === "skill" ? prompt.builtinSkills : nav.prompts;
  const lines = ["---", "layout: AgentExplorer", "aside: false",
    "title: " + title, "initialView: " + kind, "---", "", "# " + title, ""];
  lines.push("## " + prompt.guide.title, "");
  for (const entry of kind === "skill" ? ["skill"] : ["agent", "tool"]) {
    lines.push(prompt.guide[entry], "", prompt.guide.verify[entry], "");
  }
  const block = body => lines.push("~~~~text", body, "~~~~", "");
  const writePanels = panels => {
    for (const { label, source } of Object.values(panels)) {
      lines.push("### " + label, "");
      block(source);
    }
  };
  if (kind === "skill") {
    for (const [name, skill] of Object.entries(data.skills)) {
      lines.push("## " + name, "");
      block(skill.source);
    }
  } else {
    // Keep each interactive panel complete, but export identical system prompts only once.
    const agents = Object.entries(data.agents);
    const shared = agents.length > 1 && agents.every(([, agent]) =>
      agent.panels.system.source === agents[0][1].panels.system.source);
    if (shared) {
      lines.push("## " + prompt.sharedSystem, "", Object.keys(data.agents).join(", "), "");
      writePanels({ system: agents[0][1].panels.system });
    }
    for (const [name, agent] of agents) {
      lines.push(`## ${name}`, "", agent.purpose, "", prompt.target + " · " + agent.target, "",
        groups.skills + " · " + agent.skills.join(", "), "", groups.tools + " · " + agent.tools.join(", "), "");
      writePanels(shared ? { query: agent.panels.query } : agent.panels);
    }
    for (const [name, tool] of Object.entries(data.tools)) {
      const label = tool.dynamic ? `${prompt.dynamic} · Step` : `${prompt.static} · ${prompt.jobConfig}`;
      lines.push("## " + name, "", label, "", prompt.accessLabel + " · " + prompt.access[tool.access], "");
      if (tool.access === "batch") lines.push(prompt.guide.verify.batch, "");
      if (tool.scopeNote) lines.push(tool.scopeNote, "");
      writePanels(tool.panels);
      lines.push("### " + prompt.toolParameters, "");
      block(JSON.stringify(tool.parameters, null, 2));
    }
  }
  return lines.join("\n");
}
