<script setup lang="ts">
import { ref } from "vue"
import { withBase } from "vitepress"
import MemoryBook from "./MemoryBook.vue"

defineProps<{ lang: "zh" | "en" }>()
const paused = ref(false)

const features = [
  {
    page: "file_system", zh: "Markdown 记忆", en: "Markdown files", color: "#038ba9",
    icon: "M5 2.5h9l5 5v14H5z M14 3v5h5 M9 12h6m-6 4h4",
  },
  {
    page: "connector", zh: "会话采集", en: "Session capture", color: "#6361dd",
    icon: "M21 11a9 8 0 0 1-9 8q-2 0-4-.8L3 20l1.7-4.6A9 8 0 1 1 21 11Z M8 10h8m-8 4h5",
  },
  {
    page: "quick_start", zh: "Shell 与 Python", en: "Shell & Python", color: "#1875de",
    icon: "M5 4h14q3 0 3 3v10q0 3-3 3H5q-3 0-3-3V7q0-3 3-3Z M7 9l3 3-3 3m6 0h4",
  },
  {
    page: "context", zh: "共享上下文", en: "Shared context", color: "#1568da",
    icon: "M8 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0Zm13-7a3 3 0 1 1-6 0 3 3 0 0 1 6 0Zm0 14a3 3 0 1 1-6 0 3 3 0 0 1 6 0ZM8 10.5l7-4m-7 7 7 4",
  },
  {
    page: "memory_search", zh: "记忆检索", en: "Memory search", color: "#018474",
    icon: "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0ZM15 15l6 6",
  },
  {
    page: "reminder", zh: "主动提醒", en: "Reminders", color: "#d17a10",
    icon: "M4 17q2-3 2-8a6 6 0 0 1 12 0q0 5 2 8ZM10 20q2 3 4 0M12 3V1.5",
  },
]
</script>

<template>
  <figure class="capabilities" :class="{ paused }" :aria-label="lang === 'zh' ? '探索 ReMe 能力' : 'Explore ReMe features'">
    <MemoryBook />
    <a v-for="item in features" :key="item.page" :href="withBase('/' + lang + '/' + item.page)"
       :style="{ '--accent': item.color }">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="item.icon"/></svg>
      {{ item[lang] }}
    </a>
    <button type="button" :aria-label="lang === 'zh' ? (paused ? '播放动画' : '暂停动画') : (paused ? 'Play animation' : 'Pause animation')"
            @click="paused = !paused">
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path v-if="paused" d="M9 6.5 18 12l-9 5.5Z" />
        <path v-else d="M8 7h2v10H8zm6 0h2v10h-2z" />
      </svg>
    </button>
  </figure>
</template>

<style scoped>
.capabilities {
  position: relative;
  z-index: 1;
  container-type: inline-size;
  width: 105%;
  margin: 0 0 0 -2%;
  aspect-ratio: 760 / 600;
}
.capabilities::before {
  content: "";
  position: absolute;
  inset: -12%;
  pointer-events: none;
  background: radial-gradient(ellipse at 40% 47%, #31dff633, transparent 48%),
    radial-gradient(ellipse at 67% 53%, #7765fa2b, transparent 53%);
  z-index: -1;
}
.capabilities a {
  position: absolute;
  display: flex;
  align-items: center;
  gap: .55em;
  padding: .68em .94em;
  border-radius: 1.16em;
  font-size: max(13px, 2.63cqw);
  min-height: 44px;
  line-height: 1.3;
  font-weight: 590;
  letter-spacing: -.025em;
  white-space: nowrap;
  background: color-mix(in srgb, var(--vp-c-bg-elv) 96%, transparent);
  box-shadow: inset 0 0 0 1px #8eaccb38, 0 1.6cqw 3.8cqw -1.2cqw #0e4f9633;
  transition: transform .25s, box-shadow .25s;
}
.capabilities a svg {
  width: 1.85em;
  height: 1.85em;
  padding: .3em;
  border-radius: .6em;
  fill: none;
  stroke: var(--accent);
  stroke-width: 1.8;
  stroke-linecap: round;
  stroke-linejoin: round;
  background: color-mix(in srgb, var(--accent) 10%, transparent);
}
.dark .capabilities a svg { stroke: color-mix(in srgb, var(--accent) 60%, white); }
a:nth-of-type(-n+2) { top: 6%; }
a:nth-of-type(3), a:nth-of-type(4) { top: 27.5%; }
a:nth-of-type(n+5) { bottom: 8%; }
a:nth-of-type(odd) { right: 63%; }
a:nth-of-type(even) { left: 63%; }
a:nth-of-type(3) { right: 71%; }
a:nth-of-type(4) { left: 71%; }
.capabilities a:is(:hover, :focus-visible) {
  transform: translateY(-3px);
  box-shadow: inset 0 0 0 1px var(--accent), 0 1.8cqw 4cqw -1.2cqw #0e4f963d;
}
button {
  position: absolute;
  left: 50%;
  bottom: 9.5%;
  transform: translateX(-50%);
  display: grid;
  place-items: center;
  width: 44px;
  height: 44px;
  color: var(--vp-c-text-2);
}
button svg { width: 26px; height: 26px; fill: currentColor; border: 1px solid var(--vp-c-divider); border-radius: 50%; }
button:hover { color: var(--blue); }
@media (max-width: 920px) {
  .capabilities { width: min(100%, 594px); margin: 0 auto; }
}
@container (max-width: 520px) {
  .capabilities a { padding-inline: .72em; gap: .4em; }
}
@media (max-width: 520px) {
  .capabilities { aspect-ratio: 1; }
  .book { position: absolute; left: 0; top: 10.53%; }
  .capabilities a { font-size: clamp(12px, 3.7cqw, 15px); }
  a:nth-of-type(odd) { right: 52%; }
  a:nth-of-type(even) { left: 52%; }
  a:nth-of-type(-n+2) { top: 2%; }
  a:nth-of-type(n+5) { bottom: 1%; }
  a:nth-of-type(3), a:nth-of-type(4) {
    top: 22%;
    flex-direction: column;
    width: 32%;
    padding: .6em 0;
    gap: .2em;
  }
  a:nth-of-type(3) { right: 68%; }
  a:nth-of-type(4) { left: 68%; }
  button { bottom: calc(22% - 22px); }
}
@media (prefers-reduced-motion: reduce) {
  button { display: none; }
}
</style>
