---
layout: page
title: ReMe
---

<script setup>
import { withBase } from "vitepress"
import { messages } from "./.vitepress/i18n/index.mjs"
</script>

<p>
  <template v-for="({ locale }, language, index) in messages" :key="language">
    <span v-if="index"> · </span>
    <a :href="withBase('/' + language + '/')" :lang="locale.lang">{{ locale.name }}</a>
  </template>
</p>
