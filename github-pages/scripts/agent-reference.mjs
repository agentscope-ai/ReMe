import { createMarkdownRenderer } from "vitepress";
import { messages } from "../../docs/.vitepress/i18n/index.mjs";

export async function agentReference(root, lang, reference) {
  const { common, prompt } = messages[lang];
  // The explorer owns the URL fragment. Heading permalinks would change the selected entry.
  const markdown = await createMarkdownRenderer(root, {
    html: false, linkify: false, breaks: true, attrs: { disable: true }, anchor: { level: [] },
  });
  const labels = { ...prompt.agentTabs, ...prompt.flags, description: common.description, template: prompt.template };
  const render = sources => Object.fromEntries(Object.entries(sources).map(([key, source]) => {
    const label = labels[key];
    if (!label) throw new Error(`Missing ${lang} panel label for ${key}`);
    return [key, { label, source, html: markdown.render(source) }];
  }));
  const agents = {};
  for (const [name, agent] of Object.entries(reference.agents)) {
    const purpose = prompt.purpose[name];
    if (!purpose) throw new Error(`Missing ${lang} purpose for ${name}`);
    agents[name] = { ...agent, purpose, panels: render(agent.panels) };
  }
  const skills = {};
  for (const [name, skill] of Object.entries(reference.skills)) {
    skills[name] = { ...skill, html: markdown.render(skill.source.replaceAll("\r\n", "\n")) };
  }
  const tools = {};
  for (const [name, { access, parameters, panels }] of Object.entries(reference.jobs)) {
    tools[name] = {
      dynamic: Object.hasOwn(panels, "template"),
      access, scopeNote: prompt.scopeNotes[name], panels: render(panels), parameters,
    };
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
