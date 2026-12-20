<script setup lang="ts">
import { computed, ref } from "vue"
import { withBase } from "vitepress"
import examples from "../project-demo.json"

const props = defineProps<{ lang: "zh" | "en" }>()
const zh = computed(() => props.lang === "zh")
const step = ref(0)
const steps = computed(() => [
  {
    label: zh.value ? "查找" : "Find", title: zh.value ? "三次命中。" : "Three matches.",
    copy: zh.value ? "Shell 带上文件名和行号。周一和周二，都有人写下了追踪邮件 42 的任务。" : "Shell returns paths and line numbers. Both Monday and Tuesday mention tracing message 42.",
    ...examples[0], guide: "shell", link: "Shell",
  },
  {
    label: zh.value ? "去重" : "Count", title: zh.value ? "两项任务。" : "Two unique tasks.",
    copy: zh.value ? "Python 按内容去重，只返回任务数量。两份笔记都保留原样。" : "Count distinct tasks in the Python sandbox. Both notes stay unchanged.",
    ...examples[1], guide: "python", link: "Python CodeAct",
  },
  {
    label: zh.value ? "核实" : "Verify", title: zh.value ? "回到原文。" : "Check the source.",
    copy: zh.value ? "打开周二笔记的第一行。服务端先收到邮件，客户端随后才超时。" : "Read the first line of Tuesday’s note. The server accepted the message before the client timed out.",
    ...examples[2], guide: "quick_start", link: zh.value ? "完整示例" : "Full example",
  },
])
const demo = computed(() => steps.value[step.value])
</script>

<template>
  <div class="demo">
    <div class="demo-story">
      <div class="selector" role="group" :aria-label="zh ? '演示步骤' : 'Example step'">
        <button v-for="(item, i) in steps" :key="item.guide" :aria-pressed="step === i" @click="step = i">{{ item.label }}</button>
      </div>
      <div aria-live="polite">
        <h3>{{ demo.title }}</h3>
        <p>{{ demo.copy }}</p>
        <a :href="withBase('/' + lang + '/' + demo.guide)" class="more">{{ demo.link }}</a>
      </div>
    </div>
    <div class="console">
      <div class="topline"><i></i><i></i><i></i><span>{{ zh ? '命令示例' : 'Example' }} · project/mailer/</span></div>
      <pre tabindex="0"><code><b>$ </b>{{ demo.command }}</code></pre>
      <small>{{ zh ? "输出" : "Output" }}</small>
      <pre tabindex="0" class="output"><code>{{ demo.output }}</code></pre>
    </div>
  </div>
</template>
