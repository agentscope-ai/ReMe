<script setup lang="ts">
import { computed, onUnmounted, ref, shallowRef, watch } from "vue";
import { useI18n } from "./useI18n";
import ToolParameters from "./ToolParameters.vue";

const props = defineProps<{
  path: string;
  raw: boolean;
  tabs: { path: string; label: string; count?: number }[];
  source: string;
  html?: string;
  frontmatter?: Record<string, unknown>;
  schema?: Record<string, unknown>;
}>();
const { lang, text } = useI18n();
const bodyRef = ref<HTMLElement>();
const contents = ref<HTMLElement>();
const open = ref(false);
// Locale changes can replace the Markdown inside the same element.
const chapters = shallowRef<HTMLElement[]>([]);
watch([bodyRef, () => props.html], ([body]) => {
  open.value = false;
  chapters.value = Array.from(body?.querySelectorAll<HTMLElement>("h1, h2") ?? []);
}, { flush: "post" });

watch(open, (visible, _, onCleanup) => {
  if (!visible) return;
  function dismiss(event: Event) {
    if (!contents.value?.contains(event.target as Node)) open.value = false;
  }
  document.addEventListener("pointerdown", dismiss);
  document.addEventListener("focusin", dismiss);
  onCleanup(() => {
    document.removeEventListener("pointerdown", dismiss);
    document.removeEventListener("focusin", dismiss);
  });
});

function closeContents() {
  open.value = false;
  contents.value?.querySelector("button")?.focus({ preventScroll: true });
}

function jumpToChapter(heading: HTMLElement) {
  closeContents();
  heading.scrollIntoView();
}

const status = ref<"copied" | "failed">();
const copyLabel = computed(() => {
  if (status.value === "copied") return text.value.common.copied;
  if (status.value === "failed") return text.value.common.copyFailed;
  if (props.schema) return text.value.common.copyJson;
  if (props.frontmatter) return text.value.common.copyMarkdown;
  return text.value.common.copy;
});

let reset: number;
async function copy() {
  const source = props.source;
  try {
    await navigator.clipboard.writeText(source);
    if (source !== props.source) return;
    status.value = "copied";
  } catch {
    status.value = "failed";
  }
  window.clearTimeout(reset);
  reset = window.setTimeout(() => { status.value = undefined; }, 1800);
}
onUnmounted(() => window.clearTimeout(reset));
watch([() => props.path, () => props.raw, lang], () => {
  status.value = undefined;
  window.scrollTo(0, 0);
});
</script>

<template>
  <section :class="{ 'has-tabs': tabs.length }">
    <div class="toolbar">
      <nav v-if="tabs.length" class="panels" :aria-label="text.document.content">
        <a v-for="tab in tabs" :key="tab.path" :href="tab.path + (raw ? '/source' : '')"
          :aria-current="path === tab.path ? 'page' : undefined">
          {{ tab.label }} <span v-if="tab.count !== undefined" class="count">{{ tab.count }}</span>
        </a>
      </nav>
      <nav class="views" :aria-label="text.document.view">
        <a :href="path" :aria-current="!raw ? 'page' : undefined">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z" /><circle cx="12" cy="12" r="3" />
          </svg>{{ text.document.preview }}
        </a>
        <a :href="path + '/source'" :aria-current="raw ? 'page' : undefined">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16" /></svg>
          {{ text.document.source }}
        </a>
      </nav>
      <div v-if="chapters.length > 1" ref="contents" class="contents" @keydown.esc="closeContents">
        <button type="button" class="chapters" :aria-expanded="open" :aria-label="text.document.contents" @click="open = !open">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 6h13M8 12h13M8 18h13M3 6h.1M3 12h.1M3 18h.1" /></svg>
          <span>{{ text.document.contents }}</span>
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6" /></svg>
        </button>
        <ul v-if="open" class="chapter-list">
          <li v-for="(heading, i) in chapters" :key="i">
            <button type="button" @click="jumpToChapter(heading)">{{ heading.textContent }}</button>
          </li>
        </ul>
      </div>
      <button type="button" class="copy" @click="copy" aria-live="polite" :aria-label="copyLabel" :title="copyLabel">
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path v-if="status === 'copied'" d="m4 12 5 5L20 6" />
          <template v-else>
            <rect x="8" y="8" width="13" height="13" rx="2" />
            <path d="M5 16a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2" />
          </template>
        </svg>
        <span>{{ copyLabel }}</span>
      </button>
    </div>
    <pre v-if="raw" tabindex="0"><code>{{ source }}</code></pre>
    <ToolParameters v-if="schema" v-show="!raw" :key="path" :schema="schema" />
    <article v-else-if="!raw">
      <dl v-if="frontmatter" class="frontmatter" :aria-label="text.document.frontmatter">
        <template v-for="(value, key) in frontmatter" :key="key">
          <dt>{{ key }}</dt>
          <dd>{{ value }}</dd>
        </template>
      </dl>
      <div ref="bodyRef" class="body vp-doc" v-html="html" />
    </article>
  </section>
</template>

<style scoped>
section {
  --nav-offset: var(--vp-nav-height);
  --inset: clamp(16px, 2.4vw, 28px);
  container-type: inline-size;
  margin-top: 22px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  overflow: clip;
}
.toolbar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding-inline: var(--inset);
  min-height: 54px;
  background: var(--vp-c-bg);
  border-bottom: 1px solid var(--vp-c-divider);
  position: sticky;
  top: var(--nav-offset);
  z-index: 5;
}
svg { flex: none; width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; }
nav { display: flex; align-items: stretch; gap: 20px; align-self: stretch; color: var(--vp-c-text-2); }
nav a, .copy, .chapters { display: inline-flex; align-items: center; justify-content: center; gap: 7px; font-size: 14px; font-weight: 600; white-space: nowrap; }
nav a { border-bottom: 2px solid transparent; padding: 12px 0; }
nav a[aria-current] { color: var(--vp-c-brand-1); border-color: currentColor; }
nav a:hover, .chapters:hover { color: var(--vp-c-brand-1); }
nav:first-child { margin-right: auto; }
.panels { overflow-x: auto; }
.count { padding: 0 6px; background: var(--vp-c-bg-soft); border-radius: 5px; font: 600 12px/19px var(--vp-font-family-mono); }
[aria-current] .count { background: var(--vp-c-brand-soft); }
.panels + .views { gap: 2px; padding: 3px; border-radius: 8px; align-self: center; background: var(--vp-c-bg-soft); }
.panels + .views a { padding: 3px 10px; font-size: 13px; border: 0; border-radius: 6px; }
.panels + .views a[aria-current] { background: var(--vp-c-bg); box-shadow: 0 1px 3px #0002; }
.copy { min-height: 34px; padding: 4px 12px; border: 1px solid transparent; border-radius: 7px; font-size: 13px; color: var(--vp-c-brand-1); background: var(--vp-c-brand-soft); }
.copy:hover { border-color: currentColor; }
.contents { display: flex; position: relative; }
.chapters { padding: 6px; font-weight: 500; font-size: 13px; color: var(--vp-c-text-2); }
.chapters[aria-expanded=true] { color: var(--vp-c-brand-1); }
.chapters[aria-expanded=true] svg:last-child { transform: rotate(180deg); }
.chapter-list {
  position: absolute;
  top: calc(100% + 14px);
  right: 0;
  width: max-content;
  max-width: 360px;
  max-height: min(360px, 50vh);
  overflow-y: auto;
  padding: 6px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--vp-c-bg-elv);
  box-shadow: var(--vp-shadow-2);
}
.chapter-list button { width: 100%; padding: 8px 12px; border-radius: 6px; text-align: left; font-size: 14px; line-height: 1.5; overflow-wrap: anywhere; }
.chapter-list button:is(:hover, :focus-visible) { color: var(--vp-c-brand-1); background: var(--vp-c-brand-soft); }
pre { margin: 0; padding: 22px var(--inset); white-space: pre-wrap; tab-size: 2; overflow-wrap: anywhere; font: 14px/1.8 var(--vp-font-family-mono); }
.frontmatter {
  display: grid;
  grid-template-columns: fit-content(28%) minmax(0, 1fr);
  gap: 6px 22px;
  margin: 0;
  padding: 16px var(--inset);
  background: var(--vp-c-bg-alt);
  border-bottom: 1px solid var(--vp-c-divider);
  overflow-wrap: anywhere;
}
.frontmatter dt { font: 500 13px/24px var(--vp-font-family-mono); color: var(--vp-c-text-2); }
.frontmatter dd { margin: 0; font-size: 14px; line-height: 24px; white-space: pre-wrap; }
.body { padding: 28px var(--inset) 36px; overflow-wrap: anywhere; }
.body :deep(:is(h1,h2)) { scroll-margin-top: calc(var(--nav-offset) + var(--clearance, 68px)); }
.body :deep(h1) { font-size: 26px; margin: 32px 0 16px; }
.body :deep(h2) { font-size: 22px; margin-top: 32px; }
.body :deep(> :last-child) { margin-bottom: 0; }
.body :deep(li::marker) { color: var(--vp-c-brand-1); }
.body :deep(:not(pre) > code) { box-decoration-break: clone; -webkit-box-decoration-break: clone; }
.body :deep(table) {
  display: table;
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  overflow: hidden;
}
.body :deep(:is(td,th)) { vertical-align: top; padding: 10px 14px; border: 0; }
.body :deep(td) { border-top: 1px solid var(--vp-c-divider); }
.body :deep(tbody tr) { background: var(--vp-c-bg); }
.body :deep(tbody tr:hover) { background: var(--vp-c-bg-alt); }
.body :deep(td:first-child code:only-child) { padding: 0; background: none; }
.body :deep(> :first-child) { margin-top: 0; }
@media (max-width: 959px) {
  section { --nav-offset: 48px; }
}
@container (max-width: 800px) {
  .has-tabs .toolbar { flex-wrap: wrap; gap: 0 10px; padding-bottom: 8px; }
  .panels { width: 100%; }
  .panels a { padding-block: 10px; }
  .panels + .views { margin: 8px auto 0 0; }
  .has-tabs :is(.contents, .copy) { margin-top: 8px; }
  .has-tabs .body { --clearance: 112px; }
}
@container (max-width: 520px) {
  .toolbar { gap: 6px; min-height: 48px; padding: 0 12px; }
  .contents { position: static; }
  .chapter-list { top: calc(100% + 4px); right: 12px; max-width: calc(100% - 24px); }
  nav { gap: 12px; }
  nav a { font-size: 13px; }
  .panels:has(a:nth-child(3)) { justify-content: space-between; gap: 0 8px; flex-wrap: wrap; }
  .panels a { font-size: 12px; }
  .views svg, .chapters span { display: none; }
  .copy { min-width: 36px; padding-inline: 8px; }
  .chapters { min-height: 36px; gap: 2px; }
  .frontmatter { grid-template-columns: minmax(0, 1fr); gap: 1px; padding-block: 12px; }
  .frontmatter dt:not(:first-child) { margin-top: 6px; }
  .body { padding-block: 20px; }
  .body :deep(h1) { font-size: 23px; }
  .body :deep(h2) { font-size: 20px; }
  /* Stack each command above its explanation on narrow screens. */
  .body :deep(:is(table,tbody,tr,td)) { display: block; }
  .body :deep(thead) { position: absolute; clip-path: inset(50%); width: 1px; height: 1px; overflow: hidden; }
  .body :deep(td) { border: 0; padding: 0; }
  .body :deep(td + td) { margin-top: 4px; color: var(--vp-c-text-2); }
  .body :deep(tr) { padding: 10px 12px; }
  .body :deep(tr:first-child) { border-top: 0; }
}
@container (max-width: 420px) {
  .panels:lang(en):has(a:nth-child(4)) { display: grid; grid-template-columns: repeat(2, 1fr); }
}
@container (max-width: 380px) {
  .copy span { display: none; }
}
</style>
