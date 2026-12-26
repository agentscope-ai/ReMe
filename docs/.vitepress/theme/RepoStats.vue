<script setup lang="ts">
import { onMounted, ref } from "vue"
import { useI18n } from "./useI18n"

const { text } = useI18n()
const repo = "agentscope-ai/ReMe"
// Keep the supplied snapshot visible when GitHub is unavailable or rate-limited.
const stars = ref("3.9K+")
const forks = ref("576")

onMounted(async () => {
  try {
    const response = await fetch("https://api.github.com/repos/" + repo, { signal: AbortSignal.timeout(4000) })
    if (!response.ok) return
    const data = await response.json()
    if (Number.isInteger(data.stargazers_count) && Number.isInteger(data.forks_count)) {
      const count = data.stargazers_count
      stars.value = count >= 1000 ? Math.floor(count / 100) / 10 + "K+" : String(count)
      forks.value = data.forks_count.toLocaleString(text.value.locale.lang)
    }
  } catch { /* offline */ }
})
</script>

<template>
  <div class="stats">
    <a :href="'https://github.com/' + repo + '/stargazers'">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 2 3 6.7 7.2.7-5.4 4.9 1.5 7.1-6.3-3.6-6.3 3.6 1.5-7.1-5.4-4.9L9 8.7Z"/></svg>
      <strong>{{ stars }}</strong><span>{{ text.home.stars }}</span>
    </a>
    <a :href="'https://github.com/' + repo + '/forks'">
      <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="6" cy="5" r="2.5"/><circle cx="18" cy="5" r="2.5"/><circle cx="12" cy="19" r="2.5"/><path d="M6 8v1.5a3 3 0 0 0 3 3h6a3 3 0 0 0 3-3V8m-6 5v3"/></svg>
      <strong>{{ forks }}</strong><span>{{ text.home.forks }}</span>
    </a>
  </div>
</template>

<style scoped>
.stats { display:flex; gap:40px; margin-top:46px; }
a { display:grid; grid-template-columns:auto auto; gap:5px 12px; align-items:center; }
svg { width:24px; fill:none; stroke:var(--teal); stroke-width:1.8; stroke-linejoin:round; }
strong { font:650 28px/1.15 var(--vp-font-family-mono); letter-spacing:-.035em; }
span { grid-column:2; color:var(--vp-c-text-2); font-size:14px; }
a:hover { color:var(--blue); }
@media (max-width:920px) { .stats { justify-content:center; gap:30px; margin-top:28px; } strong { font-size:22px; } svg { width:20px; } a { gap:3px 7px; } }
</style>
