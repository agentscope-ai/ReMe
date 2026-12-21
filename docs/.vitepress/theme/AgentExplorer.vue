<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import { useData, withBase } from "vitepress";
import ToolIcon from "./ToolIcon.vue";
import ToolParameters from "./ToolParameters.vue";

type Kind = "agent" | "skill" | "tool";
type Agent = {
  purpose: string; target: string; order: string[]; flags: string[]; taskKey: string;
  task: string; query: string; template: string; batch: string; skills: string[]; tools: string[];
};
type Catalog = {
  agents: Record<string, Agent>;
  skills: Record<string, { description: string; body: string }>;
  toolGroups: { id?: string; names: string[] }[];
  tools: Record<string, { dynamic: boolean; access: "batch" | "local" | "public"; description: string; parameters: { properties?: Record<string, unknown> } }>;
  system: string;
};

const { frontmatter, hash, localeIndex, page } = useData();
const data = computed<Catalog>(() => frontmatter.value.catalog);
const t = (cn: string, en: string) => localeIndex.value === "zh" ? cn : en;
const kinds: Kind[] = ["agent", "skill", "tool"];
const agentIcons: Record<string, string> = {
  auto_memory: "M3 7l9-4 9 4-9 4z M3 12l9 4 9-4 M3 17l9 4 9-4",
  "auto-dream": "M20.5 14A9 9 0 0 1 10 3.5 9 9 0 1 0 20.5 14Z M17 3v6 M14 6h6",
  "auto-project": "M3 7a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z M3 10h18",
  "auto-finance": "M3 17l7-7 4 4 7-8 M15 6h6v6",
};
const panels = { query: "User Query", system: "System Prompt", task: "Task", batch: "Batch", template: "Template" };
const names = computed(() => ({
  agent: Object.keys(data.value.agents),
  skill: Object.keys(data.value.skills),
  tool: Object.keys(data.value.tools),
}));

// The server renders the default entry. Read the fragment only after hydration.
const ready = ref(false);
// VitePress closes its mobile menu on path changes. These links only change the hash.
function onSidebarClick(event: MouseEvent) {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  if (!(event.target instanceof Element) || !event.target.closest("a")) return;
  document.querySelector<HTMLElement>(".Layout > .VPBackdrop")?.click();
  window.scrollTo(0, 0);
}
onMounted(() => {
  ready.value = true;
  document.getElementById("VPSidebarNav")?.addEventListener("click", onSidebarClick);
});
onUnmounted(() => document.getElementById("VPSidebarNav")?.removeEventListener("click", onSidebarClick));
const selection = computed(() => {
  const [group, item, tab] = (ready.value ? hash.value : "").slice(1).split("/");
  const kind: Kind = kinds.find(key => key === group)
    ?? kinds.find(key => names.value[key].includes(group))
    ?? frontmatter.value.initialView;
  const entries = names.value[kind];
  const name = entries.includes(item) ? item : entries.includes(group) ? group : entries[0];
  const panel = Object.hasOwn(panels, tab) ? tab as keyof typeof panels : "query";
  return { kind, name, panel, parameters: kind === "tool" && (tab === "parameters" || tab === "yaml") };
});
const kind = computed(() => selection.value.kind);
const name = computed(() => selection.value.name);
const panel = computed(() => selection.value.panel);
const agent = computed(() => data.value.agents[name.value]);
const tool = computed(() => data.value.tools[name.value]);
const toolGroup = computed(() => data.value.toolGroups.find(group => group.names.includes(name.value)));
const parameterCount = computed(() => Object.keys(tool.value.parameters.properties ?? {}).length);
const toolAccess = computed(() => ({
  batch: t("仅限 Context Agent 批次", "Context Agent batches only"),
  local: t("CLI · 本地 MCP 或 Agent 需授权本机目录", "CLI · Local MCP and agents require a directory grant"),
  public: t("普通会话 · CLI · MCP", "Regular sessions · CLI · MCP"),
})[tool.value.access]);
const related = computed(() => Object.keys(data.value.agents).filter(key => {
  const entry = data.value.agents[key];
  return (kind.value === "skill" ? entry.skills : entry.tools).includes(name.value);
}));
const content = computed(() => {
  if (kind.value === "skill") return data.value.skills[name.value].body;
  if (kind.value === "tool") return selection.value.parameters ? JSON.stringify(tool.value.parameters, null, 2) : tool.value.description;
  return panel.value === "system" ? data.value.system : agent.value[panel.value];
});
const help = computed(() => {
  if (kind.value === "tool") return "";
  if (kind.value === "skill") return t("模型读取下方正文，省略 YAML 文件头。", "The model receives the body below without YAML front matter.");
  if (panel.value === "system") return t(
    "默认 AgentScope 使用 base_instructions。工具定义单独传入。",
    "AgentScope uses base_instructions by default. Tool definitions are passed separately.");
  if (panel.value === "task") return t(
    "默认任务来自 " + agent.value.taskKey + "。工作区的 TASK.md 可以替换这一段。",
    "The packaged task comes from " + agent.value.taskKey + ". A workspace TASK.md can replace this section.");
  if (panel.value === "template") return t(
    "原始 batch_instructions 模板。切到 Batch 查看条件筛选和路径替换后的结果。",
    "Original batch_instructions template. Select Batch to see the selected lines and resolved path.");
  if (panel.value === "batch") {
    const flags = agent.value.flags.map(f => "[" + f + "]").join(" · ");
    return name.value === "auto-finance" ? t("插件使用独立的中文模板。", "The plugin supplies its own Chinese template.")
      : t("保留通用行和 " + flags + " 行，填入示例路径。", "Keep untagged lines and " + flags + " lines. Substitute the example path.");
  }
  return name.value === "auto-finance"
    ? t("插件使用中文任务和批次说明，示例固定北京时间。", "The plugin uses Chinese task and batch text. The example fixes the Beijing timestamp.")
    : t("用空行连接各段。会话内容在调用 read_inbox 后读入。", "Sections are joined with blank lines. Session evidence arrives after read_inbox.");
});

const href = (group: Kind, item: string, tab = "query") =>
  "#" + group + "/" + item + (group === "agent" || (group === "tool" && tab === "parameters") ? "/" + tab : "");
const status = ref("");
watch(selection, () => { status.value = ""; });

// VitePress matches exact hashes. Keep the owning entry selected on subpanels and legacy links.
watch([ready, page, selection], (_, __, onCleanup) => {
  if (!ready.value) return;
  const route = withBase("/" + page.value.relativePath.replace(/\.md$/, ""));
  const url = route + href(kind.value, name.value);
  const link = document.querySelector(`#VPSidebarNav a[href="${CSS.escape(url)}"]`);
  if (!link) return;
  link.setAttribute("aria-current", "page");
  onCleanup(() => link.removeAttribute("aria-current"));
  // A subpanel link can be hidden by both its category and the top-level group.
  for (let parent = link.parentElement; parent; parent = parent.parentElement) {
    if (parent.matches(".collapsible.collapsed")) parent.querySelector<HTMLElement>(":scope > .item")?.click();
  }
  nextTick(() => link.scrollIntoView({ block: "nearest" }));
}, { flush: "post" });

async function copy() {
  try {
    await navigator.clipboard.writeText(content.value);
    status.value = t("已复制", "Copied");
  } catch {
    status.value = t("请手动复制", "Select text to copy");
  }
  window.setTimeout(() => { status.value = ""; }, 1800);
}
</script>

<template>
  <main class="explorer">
    <div v-if="kind === 'tool'" class="heading">
      <ToolIcon :name="name" :group="toolGroup?.id" />
      <div class="title">
        <h1>{{ name }}</h1>
        <span class="badge" :class="{ dynamic: tool.dynamic }">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path v-if="tool.dynamic" d="M2 12h5l3-8 4 16 3-8h5" />
            <path v-else d="M4 6h16M4 12h16M4 18h10" />
          </svg>
          {{ tool.dynamic ? t("动态描述", "Dynamic description") : t("静态描述", "Static description") }}
        </span>
      </div>
    </div>
    <h1 v-else>{{ name }}</h1>
    <template v-if="kind === 'agent'">
      <p class="target">{{ agent.purpose }} · <code>{{ agent.target }}</code></p>
      <div v-for="type in (['skill', 'tool'] as const)" :key="type" class="relation">
        <strong>{{ type === "skill" ? t("技能", "Skills") : t("工具", "Tools") }}</strong>
        <div>
          <a v-for="item in (type === 'skill' ? agent.skills : agent.tools)" :key="item"
            :href="href(type, item)">{{ item }}</a>
        </div>
      </div>
    </template>
    <template v-else>
      <p v-if="kind === 'skill'">{{ data.skills[name].description }}</p>
      <div class="relation users">
        <strong>{{ t("使用者", "Used by") }}</strong>
        <div :class="{ agents: related.length }">
          <a v-for="item in related" :key="item" :href="href('agent', item)">
            <svg viewBox="0 0 24 24" :class="item" aria-hidden="true">
              <path :d="agentIcons[item] ?? 'M12 3 3 12l9 9 9-9z'" />
            </svg>
            {{ item }}
          </a>
          <span v-if="!related.length">{{ kind === "tool" ? toolAccess : t("普通会话，以上批次均未配置", "Regular sessions only. No listed batch uses this Skill.") }}</span>
        </div>
      </div>
    </template>
    <section>
      <div class="toolbar">
        <nav v-if="kind === 'agent'" class="panels" :aria-label="t('输入段落', 'Prompt section')">
          <a v-for="(label, key) in panels" :key="key" :href="href('agent', name, key)"
            :aria-current="panel === key ? 'page' : undefined">{{ label }}</a>
        </nav>
        <nav v-else-if="kind === 'tool'" class="panels" :aria-label="t('工具定义', 'Tool definition')">
          <a :href="href('tool', name)" :aria-current="!selection.parameters ? 'page' : undefined">{{ tool.dynamic ? t("原始模板", "Template") : t("说明", "Description") }}</a>
          <a :href="href('tool', name, 'parameters')" :aria-current="selection.parameters ? 'page' : undefined">
            {{ t("参数", "Parameters") }} <span class="count">{{ parameterCount }}</span>
          </a>
        </nav>
        <strong v-else>SKILL.md</strong>
        <button @click="copy" aria-live="polite"
          :title="selection.parameters ? t('复制完整的工具参数定义', 'Copy the full tool parameter schema') : undefined">
          {{ status || (selection.parameters ? t("复制 JSON", "Copy JSON") : t("复制", "Copy")) }}
        </button>
      </div>
      <div v-if="help" class="explain">
        <div v-if="kind === 'agent' && panel === 'query'" class="order">{{ agent.order.join(" → ") }}</div>
        {{ help }}
      </div>
      <ToolParameters v-if="selection.parameters" :key="name" :schema="tool.parameters" />
      <pre v-else :key="kind + name + panel" tabindex="0"><code>{{ content }}</code></pre>
    </section>
  </main>
</template>

<style scoped>
.explorer { padding: 44px var(--reme-gutter) 80px; color: var(--vp-c-text-1); }
.heading, .title, .badge { display: flex; align-items: center; }
.heading { gap: 14px; }
.title { flex-wrap: wrap; gap: 5px 14px; min-width: 0; }
svg:not(.tool-icon) { flex: none; width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; }
.badge { gap: 5px; padding: 3px 10px; border-radius: 20px; background: var(--vp-c-bg-soft); color: var(--vp-c-text-2); font: 600 12px/20px var(--vp-font-family-base); }
.badge svg { width: 14px; height: 14px; }
.badge.dynamic { background: var(--vp-c-brand-soft); color: var(--vp-c-brand-1); }
h1 { overflow-wrap: anywhere; font-size: clamp(26px, 3vw, 32px); letter-spacing: -.02em; line-height: 1.3; font-weight: 700; }
button { border: 1px solid var(--vp-c-divider); border-radius: 7px; padding: 5px 12px; font-size: 13px; font-weight: 600; white-space: nowrap; }
a:hover, button:hover { color: var(--vp-c-brand-1); }
.panels { display: flex; align-items: center; gap: 24px; font-size: 14px; font-weight: 600; color: var(--vp-c-text-2); overflow-x: auto; }
.panels a { border-bottom: 2px solid transparent; padding: 12px 0; white-space: nowrap; }
.panels a[aria-current] { border-color: var(--vp-c-brand-1); color: var(--vp-c-brand-1); }
.count { display: inline-block; min-width: 20px; padding: 0 5px; margin-left: 3px; background: var(--vp-c-bg-soft); border-radius: 5px; text-align: center; font: 600 12px/19px var(--vp-font-family-mono); }
[aria-current] .count { background: var(--vp-c-brand-soft); }
.relation a:hover { color: var(--vp-c-brand-1); background: var(--vp-c-brand-soft); }
p { margin: 6px 0 20px; color: var(--vp-c-text-2); line-height: 1.7; overflow-wrap: anywhere; }
.target { font-size: 14px; }
.target code { font-size: 13px; }
.relation { display: flex; gap: 12px; align-items: baseline; margin-top: 10px; font-size: 14px; }
.relation strong { flex: 0 0 60px; }
.relation div { display: flex; flex-wrap: wrap; gap: 6px; }
.relation a { border: 1px solid var(--vp-c-divider); padding: 3px 9px; border-radius: 6px; font: 13px/1.6 var(--vp-font-family-mono); color: var(--vp-c-brand-1); }
.users { margin-top: 18px; gap: 14px; color: var(--vp-c-text-2); }
.users strong { flex: none; font-size: 13px; font-weight: 500; }
.users .agents { gap: 8px; }
.agents a { display: inline-flex; align-items: center; gap: 7px; padding: 6px 11px; border-radius: 8px; color: var(--vp-c-text-1); background: var(--vp-c-bg-alt); font: 500 13px/20px var(--vp-font-family-base); overflow-wrap: anywhere; }
.agents a:is(:hover, :focus-visible) { color: var(--vp-c-brand-1); background: var(--vp-c-brand-soft); border-color: currentColor; }
.agents svg { color: var(--vp-c-brand-1); }
.agents .auto-dream { color: var(--vp-c-purple-1); }
.agents .auto-project { color: var(--vp-c-yellow-1); }
.agents .auto-finance { color: var(--vp-c-green-1); }
section { margin-top: 22px; border-radius: 12px; border: 1px solid var(--vp-c-divider); overflow: hidden; }
.toolbar { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 0 18px; min-height: 52px; border-bottom: 1px solid var(--vp-c-divider); font-size: 14px; }
.explain { padding: 12px 18px; background: var(--vp-c-bg-soft); font-size: 13px; color: var(--vp-c-text-2); }
.order { color: var(--vp-c-brand-1); font: 600 13px/1.7 var(--vp-font-family-mono); margin-bottom: 4px; }
pre { margin: 0; padding: 18px; white-space: pre-wrap; overflow-wrap: anywhere; font: 14px/1.8 var(--vp-font-family-mono); max-height: 60vh; overflow-y: auto; }
@media (max-width: 850px) {
  .explorer { padding-block: 24px 52px; }
  .panels { gap: 16px; font-size: 13px; }
  .toolbar { padding: 0 12px; }
  .relation { gap: 4px; }
  .relation:not(.users) strong { flex-basis: 54px; }
  .relation a { font-size: 12px; padding: 2px 7px; }
  .users { gap: 10px; }
  .users a { padding: 6px 9px; }
  .explain, pre { padding: 12px; }
}
@media (max-width: 560px) {
  .heading { gap: 10px; }
  .title { gap: 4px 10px; }
  .users { flex-direction: column; gap: 6px; margin-top: 14px; }
  .users .agents { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); width: 100%; }
  .users a { padding: 7px 10px; font-size: 13px; }
  .toolbar { align-items: flex-start; padding-block: 8px; }
  .panels { flex-wrap: wrap; gap: 3px 14px; }
  .panels a { padding: 4px 0; }
}
</style>
