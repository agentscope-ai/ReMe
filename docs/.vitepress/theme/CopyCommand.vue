<script setup lang="ts">
import { onUnmounted, ref, watch } from "vue"
import { useI18n } from "./useI18n"

const props = defineProps<{ command: string; label: string }>()
const { text } = useI18n()
const copyStatus = ref<"copied" | "copyFailed">()
let resetCopy: number
watch(() => props.command, () => { copyStatus.value = undefined })
onUnmounted(() => window.clearTimeout(resetCopy))

async function copyCommand() {
  const command = props.command
  let result: "copied" | "copyFailed"
  try {
    await navigator.clipboard.writeText(command)
    result = "copied"
  } catch {
    result = "copyFailed"
  }
  if (command !== props.command) return
  copyStatus.value = result
  window.clearTimeout(resetCopy)
  resetCopy = window.setTimeout(() => { copyStatus.value = undefined }, 1800)
}
</script>

<template>
  <button class="copy-command" type="button" :aria-label="label" :title="label" @click="copyCommand">
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path v-if="copyStatus === 'copied'" d="m5 12 4 4L19 6" />
      <g v-else>
        <rect x="9" y="9" width="13" height="13" rx="2" />
        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
      </g>
    </svg>
    <span v-if="copyStatus" role="status">{{ text.common[copyStatus] }}</span>
  </button>
</template>
