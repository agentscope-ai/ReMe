<script setup lang="ts">
import { computed } from "vue";
import { useData } from "vitepress";
import { useCopy } from "./useCopy.mjs";
import { useI18n } from "./useI18n";

const { text } = useI18n();
const { frontmatter } = useData();
const { copy, status } = useCopy(() => String(frontmatter.value._rawMarkdown || ""));
const copied = computed(() => status.value === "copied");
const label = computed(() => copied.value ? text.value.common.copied : text.value.common.copyMarkdown);
</script>

<template>
  <div class="copy-markdown-wrap">
    <button class="copy-markdown" type="button" :class="{ copied }" :aria-label="label" :title="label" @click="copy">
      <svg v-if="!copied" viewBox="0 0 24 24" aria-hidden="true">
        <rect x="9" y="9" width="13" height="13" rx="2" />
        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
      </svg>
      <svg v-else viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 4 4L19 6" /></svg>
      <span :data-copy-label="text.common.copyMarkdown">{{ label }}</span>
    </button>
    <span v-if="status === 'copyFailed'" class="copy-error" role="status">{{ text.common.copyFailed }}</span>
  </div>
</template>
