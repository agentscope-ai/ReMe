<script setup lang="ts">
import { computed, ref } from "vue"
import { useI18n } from "./useI18n"
import CapabilityMap from "./CapabilityMap.vue"
import CopyCommand from "./CopyCommand.vue"
import ProjectDemo from "./ProjectDemo.vue"
import RepoStats from "./RepoStats.vue"
import "./home.css"

const { lang, text, url } = useI18n()
const home = computed(() => text.value.home)
const examples = {
  project: {
    agent: "auto-project",
    query: "reme list_context type=project project_name=mailer",
    path: "remefs://project/mailer/SUMMARY.md",
  },
  session: {
    agent: "auto_memory",
    query: "reme list_context type=session harness=codex session_id=mail-42",
    path: "remefs://session/codex/mail-42/SUMMARY.md",
  },
  global: {
    agent: "auto-dream",
    query: "reme list_context type=global",
    path: "remefs://global/SUMMARY.md",
  },
  plugin: {
    agent: "auto-finance",
    query: "reme list_context type=plugin agent_name=auto-finance",
    path: "remefs://plugin/auto-finance/SUMMARY.md",
  },
} as const
const selected = ref<keyof typeof examples>("project")
const scope = computed(() => ({ ...examples[selected.value], ...home.value.scopes[selected.value] }))
</script>

<template>
  <main class="product" :lang="lang">
    <section class="intro">
      <div class="hero-layout">
        <div class="hero-copy">
          <p class="product-name">ReMe <span>5</span></p>
          <h1>{{ home.headline }}<span>{{ home.emphasis }}</span></h1>
          <p class="subtitle">{{ home.subtitle }}</p>
          <div class="actions">
            <a class="cta" href="#context">{{ home.seeExample }}</a>
            <a class="more" :href="url('introduction')">{{ home.start }}</a>
          </div>
          <RepoStats />
        </div>
        <CapabilityMap />
      </div>
    </section>

    <section id="context" class="context-section">
      <div class="frame">
        <p class="kicker">{{ home.layerTitle }}</p>
        <h2>{{ home.contextTitle }}</h2>
        <p class="lead">{{ home.contextIntro }}</p>
        <div class="selector" role="group" :aria-label="home.memoryScope">
          <button v-for="(_, key) in examples" :key="key" :aria-pressed="selected === key"
                  @click="selected = key">{{ home.scopes[key].name }}</button>
        </div>
        <article class="context-layout" aria-live="polite" aria-atomic="true">
          <div class="evidence">
            <h3>{{ scope.question }}</h3>
            <dl>
              <dt>{{ home.previous }}</dt>
              <dd>{{ scope.previous }}</dd>
              <dt>{{ home.evidence }}</dt>
              <dd>{{ scope.evidence }}</dd>
            </dl>
          </div>
          <div class="note">
            <header><span>{{ home.example }}</span><code>{{ scope.agent }}</code></header>
            <p>{{ scope.answer }}</p>
            <div class="next-action"><strong>{{ home.nextAction }}</strong>{{ scope.action }}</div>
            <div class="note-source">
              <div class="summary-path">
                <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 2.5h9l5 5v14H5z M14 3v5h5 M9 12h6m-6 4h4"/></svg>
                <code>{{ scope.path }}</code>
              </div>
              <div class="context-query">
                <span aria-hidden="true">$</span>
                <code>{{ scope.query }}</code>
                <CopyCommand :command="scope.query" :label="home.copyQuery" />
              </div>
            </div>
          </div>
        </article>
        <p class="footnote">
          <template v-if="selected === 'plugin'">
            <span>{{ home.pluginSetup }}</span>
            <a class="more" :href="url('plugins/auto-finance')">{{ text.pages['plugins/auto-finance'] }}</a>
          </template>
          <template v-else>
            <span>{{ home.setup }}</span>
            <a class="more" :href="url('quick_start_context')">{{ text.pages.quick_start_context }}</a>
            <a v-if="selected === 'project'" class="more" :href="url('project_memory') + '#bind'">{{ text.pages.project_memory }}</a>
          </template>
        </p>
      </div>
    </section>

    <section id="memory" class="lab">
      <div class="frame">
        <p class="kicker">{{ home.filesTitle }}</p>
        <h2>{{ home.labTitle }}</h2>
        <p class="lead">{{ home.labIntro }}</p>
        <ProjectDemo />
        <p class="footnote"><a class="more" :href="url('quick_start')">{{ text.demo.tutorial }}</a></p>
      </div>
    </section>

    <section class="next">
      <div class="frame">
        <p class="kicker">{{ home.next }}</p>
        <h2>{{ home.workflow }}</h2>
        <p class="lead">{{ home.integrationIntro }}</p>
        <div class="paths">
          <a :href="url('quick_start_agent')">
            <svg aria-hidden="true" viewBox="0 0 32 32"><rect x="2" y="5" width="28" height="22" rx="5"/><path d="m8 11 5 5-5 5m9 0h6"/></svg>
            <h3 class="more">{{ home.connect }}</h3>
            <p>{{ home.connectIntro }}</p>
          </a>
          <a :href="url('reminder')">
            <svg aria-hidden="true" viewBox="0 0 32 32"><path d="M5 24h22q-3-4-3-10a8 8 0 0 0-16 0q0 6-3 10ZM13 28q3 4 6 0M16 3v3"/></svg>
            <h3 class="more">{{ home.reminders }}</h3>
            <p>{{ home.remindersIntro }}</p>
          </a>
          <a :href="url('plugins/')">
            <svg aria-hidden="true" viewBox="0 0 32 32"><path d="m5 12 12 12 5-5q5-5 0-10t-10 0ZM3 29l8-11M17 7l5-5m3 13 5-5"/></svg>
            <h3 class="more">{{ home.plugins }}</h3>
            <p>{{ home.pluginsIntro }}</p>
          </a>
        </div>
        <div class="actions">
          <a class="cta" :href="url('introduction')">{{ home.start }}</a>
          <a class="more" href="https://github.com/agentscope-ai/ReMe">GitHub</a>
        </div>
      </div>
    </section>
  </main>
</template>
