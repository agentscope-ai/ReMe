<script setup lang="ts">
import { computed } from "vue";
import { useData } from "vitepress";

const { frontmatter, lang } = useData();
const href = computed(() => String(frontmatter.value._sourceUrl || ""));
const label = computed(() => lang.value.startsWith("zh") ? "在 GitHub 查看源文件" : "View source on GitHub");
</script>

<template>
  <div v-if="href" class="source-link-wrap">
    <a :href="href" target="_blank" rel="noreferrer">{{ label }} ↗</a>
  </div>
</template>
