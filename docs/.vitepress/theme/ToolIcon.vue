<script setup lang="ts">
defineProps<{ name: string; group?: string; compact?: boolean }>();

const icons: Record<string, string> = {
  auto_memory: "M3 7l9-4 9 4-9 4z M3 12l9 4 9-4 M3 17l9 4 9-4",
  "auto-dream": "M20.5 14A9 9 0 0 1 10 3.5 9 9 0 1 0 20.5 14Z M17 3v6 M14 6h6",
  "auto-project": "M3 7a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z M3 10h18",
  "auto-finance": "M3 17l7-7 4 4 7-8 M15 6h6v6",
  "reme-cli": "M3 4h18v16H3z M7 9l3 3-3 3m6 0h4",
  "reme-fs-mcp": "M3 4h7v6H3zM14 14h7v6h-7zM6.5 10v7H14M17.5 14V7H10",
  "reme-record": "M13 4H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-7M18 3a2.1 2.1 0 0 1 3 3L11 16l-4 1 1-4L18 3Z",
  shell: "m5 6 6 6-6 6m8 0h6",
  python: "m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16",
  apply_patch: "M13 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V10L13 3Zm0 0v7h7M9 15h6m-3-3v6",
  view_image: "M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM3 17l5-5 4 4 4-5 5 6M9 8h.01",
  upload: "M12 16V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4",
  download: "M12 3v13m-5-5 5 5 5-5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4",
  list_frontmatter: "M8 5h13M8 12h13M8 19h13M3 5h.01M3 12h.01M3 19h.01",
  update_frontmatter: "M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM3 9h18M7 6h.01M7 13h10M7 17h6",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6",
  list_tags: "M3 5a2 2 0 0 1 2-2h7l9 9a2 2 0 0 1 0 2.8L14.8 21a2 2 0 0 1-2.8 0l-9-9V5Zm6 2.5a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0Z",
  traverse: "M9 3h6v5H9zM3 16h6v5H3zm12 0h6v5h-6zM12 8v4m-6 4v-4h12v4",
  read_inbox: "M3 13l3-9h12l3 9v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-5Zm0 0h5l2 3h4l2-3h5",
  list_context: "m12 3 10 5-10 5L2 8l10-5ZM2 12l10 5 10-5M2 16l10 5 10-5",
  manage_agent: "M12 3v4M6 7h12a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2ZM9 12v3m6-3v3M2 12v3m20-3v3",
  reminder_inbox: "M5 10a7 7 0 0 1 14 0v4l2 3H3l2-3v-4Zm5 10a2.5 2.5 0 0 0 4 0",
  reminder_outbox: "M5 10a7 7 0 0 1 14 0v4l2 3H3l2-3v-4Zm5 10a2.5 2.5 0 0 0 4 0",
  health_check: "M2 12h5l3-9 4 18 3-9h5",
  help: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM9 9a3 3 0 1 1 5 2.2c-1.5 1-2 1.3-2 2.8m0 3h.01",
  version: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM12 8h.01M11 12h1v5m-1 0h2",
};
</script>

<template>
  <svg class="tool-icon" :class="[group ?? name, { compact }]" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path :d="icons[name] ?? 'M4 4h6v6H4zm10 0h6v6h-6zM4 14h6v6H4zm10 0h6v6h-6z'" />
  </svg>
</template>

<style scoped>
.tool-icon {
  flex: none;
  width: 44px;
  height: 44px;
  padding: 9px;
  border-radius: 12px;
  color: white;
  background: linear-gradient(140deg, #65758c, #334155);
  box-shadow: inset 0 1px 0 #ffffff38, 0 3px 7px #17264a1a;
}
.files, .reme-cli, .reme-fs-mcp, .auto_memory { background: linear-gradient(140deg, #139cc6, #1665d8 72%, #3f53d2); }
.retrieval, .auto-finance { background: linear-gradient(140deg, #0eaa9a, #05706e); }
.agent, .reme-record, .auto-dream { background: linear-gradient(140deg, #9471e5, #5b42c9); }
@media (max-width: 850px) {
  .tool-icon { width: 36px; height: 36px; border-radius: 10px; padding: 7px; }
}
.auto-project { background: linear-gradient(140deg, #da9733, #b15c16); }
.compact { width: 16px; height: 16px; padding: 0; background: none; border-radius: 0; box-shadow: none; color: var(--vp-c-brand-1); }
.compact:is(.auto-dream, .reme-record) { color: var(--vp-c-purple-1); }
.compact.auto-project { color: var(--vp-c-yellow-1); }
.compact.auto-finance { color: var(--vp-c-green-1); }
</style>
