<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { useData, useRoute, withBase } from "vitepress";
import { messages, nextLanguage } from "../i18n/index.mjs";
import { useI18n } from "./useI18n";

const { localeIndex, page } = useData();
const route = useRoute();
const { lang } = useI18n();
const target = computed(() => nextLanguage(lang.value));
const label = computed(() => messages[target.value].locale.switchTo);
// The server never sees the fragment. Add it after hydration so the link is patched.
const ready = ref(false);
onMounted(() => { ready.value = true; });
const href = computed(() => {
  const path = page.value.relativePath.slice(lang.value.length + 1)
    .replace(/(^|\/)index\.md$/, "$1").replace(/\.md$/, "");
  return withBase(`/${target.value}/${path}`) + (ready.value ? route.hash : "");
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
