<script setup lang="ts">
import { computed, ref } from "vue"
import { withBase } from "vitepress"
import CapabilityMap from "./CapabilityMap.vue"
import ProjectDemo from "./ProjectDemo.vue"
import RepoStats from "./RepoStats.vue"
import "./home.css"

const props = defineProps<{ lang: "zh" | "en" }>()
const zh = computed(() => props.lang === "zh")
const url = (page: string) => withBase(`/${props.lang}/${page}`)
const selected = ref(0)
const scopes = computed(() => [
  {
    name: zh.value ? "会话" : "Session", agent: "auto_memory", type: "session",
    path: "auto_memory/codex/mail-42/OVERVIEW.md",
    question: zh.value ? "上次查到哪里了？" : "Where did we leave off?",
    answer: zh.value ? "邮件 42 在客户端超时前就已被服务器接收。下一步，用相同的消息 ID 重试，检查是否重复投递。" : "The server accepted message 42 before the client timed out. Retry with the same ID and check for a second delivery.",
    guide: "connector",
  },
  {
    name: zh.value ? "项目" : "Project", agent: "auto-project", type: "project",
    path: "project/mailer/OVERVIEW.md",
    question: zh.value ? "为什么暂缓调整重试次数？" : "Why are retries on hold?",
    answer: zh.value ? "邮件服务的去重测试还没通过验证。项目组决定先检查服务端，再调整所有客户端的重试策略。" : "The mailer team agreed to verify server-side deduplication before changing the retry policy across clients.",
    guide: "context",
  },
  {
    name: zh.value ? "全局" : "Global", agent: "auto-dream", type: "global",
    path: "global/OVERVIEW.md",
    question: zh.value ? "我希望报告包含什么？" : "What should a report include?",
    answer: zh.value ? "在多个项目里，我都要求报告先写下一步要做的事，再附上支持结论的文件路径和行号。" : "Across projects, I ask for the next action first, followed by the file paths and line numbers that support it.",
    guide: "memory",
  },
])
const scope = computed(() => scopes.value[selected.value])
</script>

<template>
  <main class="product" :lang="lang">
    <section class="intro">
      <div class="hero-layout">
        <div class="hero-copy">
          <p class="product-name">ReMe <span>5</span></p>
          <h1>{{ zh ? "换个 Agent，" : "Switch agents. " }}<span>{{ zh ? "接着做。" : "Keep your context." }}</span></h1>
          <p class="subtitle"><template v-if="zh">面向 AI Agent 的<span>本地优先记忆文件系统与统一上下文层。</span></template><template v-else>A local-first memory file system and a unified context layer for AI agents.</template></p>
          <div class="actions">
            <a class="cta" :href="url('quick_start')">{{ zh ? "快速开始" : "Get started" }}</a>
            <a class="more" :href="url('architecture')">{{ zh ? "了解工作原理" : "How it works" }}</a>
          </div>
          <RepoStats />
        </div>
        <CapabilityMap :lang="lang" />
      </div>
    </section>

    <section class="lab">
      <div class="frame">
        <p class="kicker">ReMe File System</p>
        <h2>{{ zh ? "从项目笔记里，找到依据。" : "From project notes to evidence." }}</h2>
        <p class="lead">{{ zh ? "邮件为什么发了两次？用 Shell 搜索 mailer 项目的排障笔记，用 Python 统计待办，再打开原文核实超时前发生了什么。" : "Why did an email arrive twice? Search the mailer project with Shell, count distinct tasks in Python and read what happened just before the timeout." }}</p>
        <ProjectDemo :lang="lang" />
        <div class="actions">
          <a class="more" :href="url('file_system')">{{ zh ? "探索文件系统" : "Explore the file system" }}</a>
          <a class="more" :href="url('memory_search')">{{ zh ? "检索记忆" : "Search memory" }}</a>
        </div>
      </div>
    </section>

    <section class="context-section">
      <div class="frame context-layout">
        <div>
          <p class="kicker">Unified Context Layer</p>
          <h2>{{ zh ? "记住什么，" : "The right context," }}<br>{{ zh ? "取决于下一步。" : "at the right scope." }}</h2>
          <p class="lead">{{ zh ? "配置模型、授权日志并绑定项目后，Context Agent 会从新对话中整理会话进展、项目决策和跨项目偏好。切换范围，看看下一位 Agent 能查到什么。" : "With a model, approved logs and project mappings, Context Agents turn new conversations into session summaries, project decisions and lasting preferences. Choose a scope to explore a sample overview." }}</p>
          <a class="more" :href="url('context_agent')">{{ zh ? "认识 Context Agent" : "Meet the Context Agents" }}</a>
        </div>
        <div class="scope-browser">
          <div class="selector" role="group" :aria-label="zh ? '记忆范围' : 'Memory scope'">
            <button v-for="(item, i) in scopes" :key="item.type" :aria-pressed="i === selected" @click="selected = i">{{ item.name }}</button>
          </div>
          <article aria-live="polite" class="note">
            <header><code>{{ scope.agent }}</code><span>{{ zh ? "示例" : "Example" }}</span></header>
            <h3>{{ scope.question }}</h3>
            <p>{{ scope.answer }}</p>
            <code class="note-path">{{ scope.path }}</code>
            <a class="more" :href="url(scope.guide)">{{ zh ? "查看对应指南" : "Read the guide" }}</a>
          </article>
        </div>
      </div>
    </section>

    <section class="next frame">
      <p class="kicker">{{ zh ? "从这里开始" : "Make it yours" }}</p>
      <h2>{{ zh ? "把 ReMe 接入你的工作流。" : "Bring ReMe into your workflow." }}</h2>
      <div class="paths">
        <a :href="url('integration')">
          <svg viewBox="0 0 32 32"><rect x="2" y="5" width="28" height="22" rx="5"/><path d="m8 11 5 5-5 5m9 0h6"/></svg>
          <h3 class="more">{{ zh ? "接入你的 Agent" : "Connect your agent" }}</h3>
          <p>{{ zh ? "已有终端？安装 ReMe Skill，用 CLI 读写记忆。也可以通过 HTTP 或 MCP 调用。" : "Add the ReMe Skill to an agent with a terminal, or connect a client over HTTP or MCP." }}</p>
        </a>
        <a :href="url('reminder')">
          <svg viewBox="0 0 32 32"><path d="M5 24h22q-3-4-3-10a8 8 0 0 0-16 0q0 6-3 10ZM13 28q3 4 6 0M16 3v3"/></svg>
          <h3 class="more">{{ zh ? "处理重要提醒" : "Review reminders" }}</h3>
          <p>{{ zh ? "查收有依据的提醒，让个人助手决定如何通知你。" : "Check the evidence behind a reminder and let your personal assistant handle delivery." }}</p>
        </a>
        <a :href="url('plugins/')">
          <svg viewBox="0 0 32 32"><path d="m5 12 12 12 5-5q5-5 0-10t-10 0ZM3 29l8-11M17 7l5-5m3 13 5-5"/></svg>
          <h3 class="more">{{ zh ? "开发领域插件" : "Build a plugin" }}</h3>
          <p>{{ zh ? "参考 Finance Watch，接入新的数据源，定义哪些事件值得记录或提醒。" : "Follow Finance Watch to connect a source and decide which events deserve a note or an alert." }}</p>
        </a>
      </div>
    </section>
  </main>
</template>
