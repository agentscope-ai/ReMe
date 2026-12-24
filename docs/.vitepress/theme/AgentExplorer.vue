<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import { useData, withBase } from "vitepress";
import { useI18n } from "./useI18n";
import ToolIcon from "./ToolIcon.vue";
import PromptDocument from "./PromptDocument.vue";

type Kind = "agent" | "skill" | "tool";
type Panel = { label: string; source: string; html: string };
type Agent = {
  purpose: string; target: string; panels: Record<string, Panel>;
  skills: string[]; tools: string[];
};
type Catalog = {
  agents: Record<string, Agent>;
  skills: Record<string, { source: string; frontmatter: Record<string, unknown>; html: string }>;
  toolGroups: { id?: string; names: string[] }[];
  tools: Record<string, {
    dynamic: boolean; access: "batch" | "local" | "public"; scopeNote?: string;
    panels: Record<string, Panel>; parameters: { properties?: Record<string, unknown> };
  }>;
};

const { text, url } = useI18n();
const { frontmatter, hash, page } = useData();
const data = computed<Catalog>(() => frontmatter.value.catalog);
const kinds: Kind[] = ["agent", "skill", "tool"];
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
  const [group, item, tab, view] = (ready.value ? hash.value : "").slice(1).split("/");
  const kind: Kind = kinds.find(key => key === group)
    ?? kinds.find(key => names.value[key].includes(group))
    ?? frontmatter.value.initialView;
  const entries = names.value[kind];
  const name = entries.includes(item) ? item : entries.includes(group) ? group : entries[0];
  return { kind, name, tab, source: tab === "source" || view === "source" };
});
const kind = computed(() => selection.value.kind);
const name = computed(() => selection.value.name);
const agent = computed(() => data.value.agents[name.value]);
const skill = computed(() => data.value.skills[name.value]);
const tool = computed(() => data.value.tools[name.value]);
const toolGroup = computed(() => data.value.toolGroups.find(group => group.names.includes(name.value)));
const related = computed(() => Object.keys(data.value.agents).filter(key => {
  const entry = data.value.agents[key];
  return (kind.value === "skill" ? entry.skills : entry.tools).includes(name.value);
}));
const href = (group: Kind, item: string, tab = group === "agent" ? "query" : "") =>
  "#" + group + "/" + item + (tab ? "/" + tab : "");
// Open the description this agent sees, not the first variant in the catalog.
function agentLink(group: "skill" | "tool", item: string) {
  if (item === "manage_reminder") return href(group, item, "sender");
  if (item === "read_inbox") return href(group, item, name.value === "auto-finance" ? "finance" : "harness");
  return href(group, item);
}
const guide = computed(() => {
  if (kind.value === "agent") return { key: "agent", page: "manage_agent", anchor: "#task" } as const;
  if (kind.value === "skill") return name.value === "reme-cli"
    ? { key: "skill", page: "quick_start_agent", anchor: "#skill" } as const
    : { key: "skill", page: "skill_config", anchor: "" } as const;
  if (tool.value.access === "batch") return { key: "batch", page: "context_agent", anchor: "#inbox" } as const;
  return { key: "tool", page: "reference/jobs", anchor: "#" + name.value.replaceAll("_", "-") } as const;
});
const panels = computed(() => {
  if (kind.value === "skill") return [];
  const entry = kind.value === "agent" ? agent.value : tool.value;
  return Object.entries(entry.panels).map(([key, panel]) => ({
    key, ...panel, path: href(kind.value, name.value, key === "description" ? "" : key),
  }));
});
const tabs = computed(() => {
  if (kind.value !== "tool") return panels.value;
  return [...panels.value, {
    key: "parameters", path: href("tool", name.value, "parameters"), label: text.value.prompt.parameters,
    count: Object.keys(tool.value.parameters.properties ?? {}).length,
  }];
});
const current = computed(() => {
  let { tab } = selection.value;
  if (kind.value === "tool") {
    // Old tool source links opened the unformatted Step template.
    if (tab === "source") tab = "template";
    if (tab === "yaml") tab = "parameters";
  }
  return tabs.value.find(item => item.key === tab) ?? tabs.value[0];
});
const documentView = computed(() => {
  if (kind.value === "skill") return { ...skill.value, path: href("skill", name.value) };
  const tab = current.value;
  if ("source" in tab) return { path: tab.path, source: tab.source, html: tab.html };
  const schema = tool.value.parameters;
  return { path: tab.path, source: JSON.stringify(schema, null, 2), schema };
});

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

</script>

<template>
  <main class="explorer" :data-kind="kind">
    <div class="heading">
      <ToolIcon :name="name" :group="kind === 'tool' ? toolGroup?.id : undefined" />
      <div class="title">
        <template v-if="kind === 'skill'">
          <strong class="skill-name">{{ name }}</strong>
          <span class="filename">SKILL.md</span>
          <span v-if="!related.length" class="badge">{{ text.prompt.regular }}</span>
        </template>
        <h1 v-else>{{ name }}</h1>
        <span v-if="kind === 'agent'" class="badge">{{ agent.purpose }}</span>
        <span v-else-if="kind === 'tool'" class="badge" :class="{ dynamic: tool.dynamic }">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path v-if="tool.dynamic" d="M2 12h5l3-8 4 16 3-8h5" />
            <path v-else d="M4 6h16M4 12h16M4 18h10" />
          </svg>
          {{ tool.dynamic ? text.prompt.dynamic : text.prompt.static }}
        </span>
      </div>
    </div>
    <template v-if="kind === 'agent'">
      <div class="relation">
        <strong>{{ text.prompt.target }}</strong>
        <code class="target">{{ agent.target }}</code>
      </div>
      <div v-for="type in (['skill', 'tool'] as const)" :key="type" class="relation">
        <strong>{{ type === "skill" ? text.groups.skills : text.groups.tools }}</strong>
        <div>
          <a v-for="item in (type === 'skill' ? agent.skills : agent.tools)" :key="item" :href="agentLink(type, item)">
            <ToolIcon v-if="type === 'skill'" :name="item" compact />{{ item }}
          </a>
        </div>
      </div>
    </template>
    <div v-else-if="related.length" class="relation users">
      <strong>{{ text.prompt.usedBy }}</strong>
      <div>
        <a v-for="item in related" :key="item" :href="href('agent', item)">
          <ToolIcon :name="item" compact />{{ item }}
        </a>
      </div>
    </div>
    <div v-if="kind === 'tool'" class="relation users">
      <strong>{{ text.prompt.accessLabel }}</strong>
      <span>{{ text.prompt.access[tool.access] }}<template v-if="tool.scopeNote"> · {{ tool.scopeNote }}</template></span>
    </div>
    <details class="prompt-guide" :key="name">
      <summary>{{ text.prompt.guide.title }}</summary>
      <p>{{ text.prompt.guide[guide.key] }}</p>
      <p>{{ text.prompt.guide.verify[guide.key] }}</p>
      <a :href="url(guide.page) + guide.anchor">{{ text.pages[guide.page] }}</a>
    </details>
    <PromptDocument v-bind="documentView" :tabs="tabs" :raw="selection.source" />
  </main>
</template>

<style scoped>
.explorer {
  max-width: 1160px;
  margin-inline: auto;
  padding: 32px var(--reme-gutter) 80px;
  color: var(--vp-c-text-1);
}
.prompt-guide { margin-top: 16px; font-size: 14px; line-height: 1.7; color: var(--vp-c-text-2); }
.prompt-guide summary { cursor: pointer; color: var(--vp-c-brand-1); }
.prompt-guide p { margin: 8px 0; max-width: 80ch; }
.prompt-guide a { color: var(--vp-c-brand-1); margin-right: 16px; display: inline-block; }
.heading, .title, .badge { display: flex; align-items: center; }
.heading { gap: 14px; }
.title { flex-wrap: wrap; gap: 5px 14px; min-width: 0; }
svg:not(.tool-icon) { flex: none; width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; }
.badge { gap: 5px; padding: 3px 10px; border-radius: 20px; background: var(--vp-c-bg-soft); color: var(--vp-c-text-2); font: 600 12px/20px var(--vp-font-family-base); }
.badge svg { width: 14px; height: 14px; }
.badge.dynamic { background: var(--vp-c-brand-soft); color: var(--vp-c-brand-1); }
h1, .skill-name { display: block; overflow-wrap: anywhere; font-size: clamp(26px, 3vw, 32px); letter-spacing: -.02em; line-height: 1.3; font-weight: 700; }
.filename { font: 500 15px/1.5 var(--vp-font-family-mono); color: var(--vp-c-text-2); }
.filename::before { content: "/"; margin-right: 12px; color: var(--vp-c-text-3); opacity: .55; }
.heading { margin-bottom: 18px; }
.target { font-size: 13px; overflow-wrap: anywhere; }
.relation { display: flex; gap: 12px; align-items: baseline; margin-top: 10px; color: var(--vp-c-text-2); font-size: 14px; }
.relation strong { flex: 0 0 48px; font-size: 13px; font-weight: 500; }
.relation div { display: flex; flex-wrap: wrap; gap: 7px; min-width: 0; }
.relation a {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid var(--vp-c-divider);
  padding: 4px 10px;
  border-radius: 7px;
  color: var(--vp-c-text-1);
  background: var(--vp-c-bg-alt);
  font: 500 13px/20px var(--vp-font-family-mono);
  overflow-wrap: anywhere;
}
.relation a:is(:hover, :focus-visible) { color: var(--vp-c-brand-1); background: var(--vp-c-brand-soft); border-color: currentColor; }
.users strong { flex-basis: auto; white-space: nowrap; }
.users span { overflow-wrap: anywhere; min-width: 0; }
.users a { padding-block: 6px; font-family: var(--vp-font-family-base); }
@media (max-width: 959px) {
  .explorer { padding-block: 24px 52px; }
  .filename { font-size: 13px; }
}
@media (max-width: 560px) {
  .heading { gap: 10px; }
  .title { gap: 4px 10px; }
  .relation { flex-direction: column; gap: 6px; }
  .relation strong { flex-basis: auto; }
  .relation a { padding: 4px 7px; font-size: 12px; }
  .users div:has(a) { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); width: 100%; }
}
</style>
