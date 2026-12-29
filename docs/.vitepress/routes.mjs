// Page names refer to files under docs/{lang}. Keep the tab order in one place.
export const sections = {
  start: {
    first: ["introduction", "installation"],
    handsOn: ["quick_start", "quick_start_agent", "quick_start_context"],
  },
  guide: {
    connect: ["guide", "integration", "http_api", "mcp", "embedding"],
    files: ["file_system", "memory_files", "memory_search", "shell", "python"],
    context: ["context", "connector", "project_memory", "manage_agent", "reminder"],
    api: ["configuration", "model_config", "skill_config", "runtime", "reference/jobs"],
    operations: ["deployment", "troubleshooting"],
  },
  principles: {
    foundations: ["architecture"],
    memoryInfrastructure: ["memory_fs", "shell_engine", "python_engine", "native_engine"],
    indexes: ["indexes/overview", "indexes/full_text", "indexes/tags", "indexes/links", "indexes/context"],
    contextLayer: ["memory", "data_collection", "inbox_scheduling", "context_agent", "proactive"],
  },
  developers: {
    developerStart: ["developers", "plugins/", "plugins/manifest"],
    plugins: ["plugins/job_step", "plugins/storage_backend", "plugins/harness_connector", "plugins/domain_context_agent"],
    application: ["routes", "agent_wrapper"],
    pluginChecks: ["plugins/testing"],
    examples: ["plugins/auto-finance"],
    openSource: ["overview", "contributing"],
  },
  prompts: {
    explorer: ["prompts", "prompts/skills"],
  },
  research: {
    research: ["research"],
    papers: ["papers/reme", "papers/expg", "papers/home"],
    longMemory: ["benchmarks/longmemeval", "benchmarks/beam"],
    multimodal: ["benchmarks/memlens", "benchmarks/mobilemem"],
    proactiveBench: ["benchmarks/pibench"],
    benchmarks: ["performance"],
  },
  blog: {
    articles: ["blog/", "blog/reme5"],
  },
};

const routes = new Map();
for (const [tab, groups] of Object.entries(sections)) {
  for (const slug of Object.values(groups).flat()) {
    if (routes.has(slug)) throw new Error("Duplicate documentation route: " + slug);
    routes.set(slug, slug === tab || slug.startsWith(tab + "/") ? slug : tab + "/" + slug);
  }
}

export function tabRoute(slug) {
  return routes.get(slug) ?? slug;
}

export function publicPath(file) {
  const [lang, ...parts] = file.split("/");
  if (!parts.length) return file;
  const slug = parts.join("/").replace(/(^|\/)index\.md$/, "$1").replace(/\.md$/, "");
  const route = tabRoute(slug);
  return lang + "/" + route + (route.endsWith("/") || !route ? "index.md" : ".md");
}
