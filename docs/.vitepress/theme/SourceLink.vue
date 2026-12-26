<script setup lang="ts">
import { computed } from "vue";
import { useData } from "vitepress";
import { useI18n } from "./useI18n";

const { text } = useI18n();
const { frontmatter } = useData();
const href = computed(() => String(frontmatter.value._sourceUrl || ""));
</script>

<template>
  <div v-if="href" class="source-link-wrap">
    <a :href="href" target="_blank" rel="noreferrer">{{ text.common.sourceLink }} ↗</a>
  </div>
</template>
