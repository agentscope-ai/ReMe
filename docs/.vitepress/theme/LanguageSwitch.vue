<script setup lang="ts">
import { computed } from "vue";
import { useData, withBase } from "vitepress";

const { localeIndex, page, hash } = useData();
const target = computed(() => localeIndex.value === "en" ? "zh" : "en");
const label = computed(() => target.value === "en" ? "Switch to English" : "切换到简体中文");
const href = computed(() => {
  const path = page.value.relativePath.replace(/^(zh|en)\//, "").replace(/(^|\/)index\.md$/, "$1").replace(/\.md$/, "");
  return withBase(`/${target.value}/${path}`) + hash.value;
});
</script>

<template>
  <a v-if="localeIndex !== 'root'" class="language-switch" :href="href"
     :hreflang="target" :lang="target" :aria-label="label" :title="label">
    <span class="vpi-languages" aria-hidden="true"></span>
  </a>
</template>

<style scoped>
.language-switch {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 44px;
  height: 44px;
  flex-shrink: 0;
  color: var(--vp-c-text-2);
  font-size: 20px;
}
.language-switch:hover, .language-switch:focus-visible { color: var(--vp-c-brand-1); }
@media (min-width: 1280px) {
  .language-switch { margin-left: 8px; width: 52px; justify-content: flex-start; }
  .language-switch::before {
    content: "";
    margin-right: 19px;
    width: 1px;
    height: 24px;
    background: var(--vp-c-divider);
  }
}
</style>
