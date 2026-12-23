<script setup lang="ts">
import { computed, ref } from "vue"
import { useI18n } from "./useI18n"
import CopyCommand from "./CopyCommand.vue"
import setup from "../project-setup.json"
import examples from "../project-demo.json"

const { text, url } = useI18n()
const step = ref(0)
const steps = computed(() => [
  { ...text.value.demo.verify, ...examples[2], guide: "shell", link: text.value.home.features.shell },
  { ...text.value.demo.shell, ...examples[0], guide: "shell", link: text.value.home.features.shell },
  { ...text.value.demo.python, ...examples[1], guide: "python", link: text.value.home.features.python },
])
const demo = computed(() => steps.value[step.value])
</script>

<template>
  <div class="demo">
    <div class="demo-story">
      <div class="selector" role="group" :aria-label="text.demo.step">
        <button v-for="(item, i) in steps" :key="item.command" :aria-pressed="step === i" @click="step = i">{{ item.label }}</button>
      </div>
      <div aria-live="polite">
        <h3>{{ demo.title }}</h3>
        <p>{{ demo.copy }}</p>
        <a :href="url(demo.guide)" class="more">{{ demo.link }}</a>
      </div>
    </div>
    <div class="console" aria-live="polite" aria-atomic="true">
      <div class="topline">
        <i></i><i></i><i></i>
        <span>project/mailer/</span>
        <CopyCommand :command="demo.command" :label="text.demo.copyCommand" />
      </div>
      <pre class="command" :aria-label="text.demo.command"><code><span
        v-for="(part, index) in demo.parts" :key="index" :style="{ color: part.color }"
      >{{ part.content }}</span></code></pre>
      <small>{{ text.demo.output }}</small>
      <pre class="output"><code>{{ demo.output }}</code></pre>
    </div>
  </div>
  <details class="demo-setup">
    <summary>{{ text.demo.run }}</summary>
    <div class="setup-body">
      <p><a :href="url('installation') + '#install'">{{ text.demo.install }}</a> · {{ text.demo.prepare }}</p>
      <section v-for="key in (['start', 'notes'] as const)" :key="key">
        <h4>{{ text.demo[key] }}</h4>
        <div class="setup-command">
          <pre><code>{{ setup[key] }}</code></pre>
          <CopyCommand :command="setup[key]" :label="text.demo.copyCommand + ' · ' + text.demo[key]" />
        </div>
      </section>
      <p>{{ text.demo.check }}</p>
    </div>
  </details>
</template>
