<script setup lang="ts">
import { useCopy } from "./useCopy.mjs"
import { useI18n } from "./useI18n"

const props = defineProps<{ command: string; label: string }>()
const { text } = useI18n()
const { copy, status } = useCopy(() => props.command)
</script>

<template>
  <button class="copy-command" type="button" :aria-label="label" :title="label" @click="copy">
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path v-if="status === 'copied'" d="m5 12 4 4L19 6" />
      <g v-else>
        <rect x="9" y="9" width="13" height="13" rx="2" />
        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
      </g>
    </svg>
    <span v-if="status" role="status">{{ text.common[status] }}</span>
  </button>
</template>
