<script setup lang="ts">
import { computed } from "vue";
import { withBase } from "vitepress";

const props = defineProps<{ lang: "zh" | "en" }>();
const zh = computed(() => props.lang === "zh");
const url = (page: string) => withBase(`/${props.lang}/${page}`);
const guides = [
  ["file_system", "File System", "用 Shell 找原文，用 Python 整理文件。", "Find source lines with Shell and transform files with Python."],
  ["context_agent", "Context Agent", "把多个会话的记录整理为可检索的项目记忆。", "Turn session logs into searchable project memory."],
  ["plugins/", "Plugins", "接入新会话格式，或构建领域 Agent。", "Connect another harness or build a domain agent."],
];
</script>

<template>
  <main class="home">
    <section class="hero">
      <div>
        <p class="label">REME / AGENT MEMORY</p>
        <h1>{{ zh ? "让 Agent 共享记忆" : "Shared memory for agents" }}</h1>
        <p>{{ zh ? "把交接记录保存在自己的工作区。换一个 Agent，仍能读到原文、找到依据，接着做下去。" : "Keep handoffs in your own workspace. A new agent can read the original notes, check the source and pick up where you left off." }}</p>
        <a class="primary" :href="url('quick_start')">{{ zh ? "快速开始" : "Quick start" }} →</a>
        <a :href="url('blog/reme5')">{{ zh ? "读 ReMe 博客" : "Read the ReMe story" }}</a>
      </div>
      <div class="terminal">
        <div>● &nbsp; ● &nbsp; ● <span>reme / shell</span></div>
        <pre><code><b>$</b> reme shell cmd="cat remefs://project/tue.md"
The server accepted mail 42 before the client timed out.
TODO trace message 42
TODO test retry with the same message ID

<b>$</b> reme python code="print(len(reme.grep('TODO', 'remefs://project/tue.md').matches))"
2</code></pre>
      </div>
    </section>
    <section class="guides">
      <a v-for="([page, title, cn, en], i) in guides" :key="page" :href="url(page)">
        <span class="label">0{{ i + 1 }} ↗</span>
        <h2>{{ title }}</h2>
        <p>{{ zh ? cn : en }}</p>
      </a>
    </section>
  </main>
</template>

<style scoped>
.home { max-width: 1200px; padding: clamp(36px, 7vw, 104px) 6% 64px; margin: auto; }
.hero, .guides { display: grid; gap: 32px; }
.hero { grid-template-columns: 1fr 1fr; align-items: center; margin-bottom: 72px; }
.label { color: var(--vp-c-brand-1); font: 600 13px var(--vp-font-family-mono); letter-spacing: .1em; }
h1 { font-size: clamp(36px, 4.4vw, 60px); line-height: 1.12; letter-spacing: -.04em; font-weight: 700; margin: 20px 0; }
p { color: var(--vp-c-text-2); line-height: 1.75; }
.hero a { display: inline-block; margin: 28px 20px 0 0; font-weight: 600; }
.primary { background: var(--vp-c-brand-3); color: white; border-radius: 24px; padding: 10px 22px; }
.terminal { min-width: 0; background: #102a26; color: #effff8; border-radius: 16px; padding: 24px; box-shadow: 0 20px 45px #05352c1a; }
.terminal div, b { color: #79deb8; font-size: 12px; }
.terminal span { float: right; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; font: 14px/1.75 var(--vp-font-family-mono); margin-top: 24px; }
.guides { grid-template-columns: repeat(3, 1fr); }
.guides a { padding: 24px 0; border-top: 1px solid var(--vp-c-divider); }
.guides a:hover { border-color: var(--vp-c-brand-1); }
h2 { margin: 14px 0 8px; font-size: 23px; font-weight: 600; }
@media (max-width: 800px) { .hero, .guides { grid-template-columns: 1fr; } .guides { gap: 0; } .hero { margin-bottom: 40px; } }
</style>
