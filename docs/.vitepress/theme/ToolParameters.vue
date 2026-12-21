<script setup>
import { computed, ref } from "vue";
import { useData } from "vitepress";
import { alternatives, parameterMode, parameterRows } from "./tool-parameters.mjs";

const props = defineProps({ schema: { type: Object, required: true }, nested: Boolean });
const { localeIndex } = useData();
const zh = computed(() => localeIndex.value === "zh");
const t = (cn, en) => zh.value ? cn : en;
const selected = ref();
const expanded = ref([]);
const mode = computed(() => parameterMode(props.schema));
const options = computed(() => alternatives(props.schema, zh.value));
const rows = computed(() => parameterRows(props.schema, zh.value, selected.value));
const labels = computed(() => ({
  required: t("必填", "Required"), optional: t("可选", "Optional"),
  conditional: t("条件必填", "Conditional"), alternative: t("至少一项", "At least one"),
  exclusive: t("二选一", "Choose one"), excluded: t("不可用", "Unavailable"),
}));
function toggle(name) {
  expanded.value = expanded.value.includes(name)
    ? expanded.value.filter(item => item !== name) : [...expanded.value, name];
}
</script>

<template>
  <div class="parameters">
    <div v-if="!rows.length" class="empty">
      <code>{ }</code>{{ t("该工具无需传入参数", "This tool takes no parameters") }}
    </div>
    <template v-else>
      <div v-if="options.length" class="alternatives">
        {{ t("至少提供一项", "Provide at least one") }}
        <code v-for="option in options" :key="option">{{ option }}</code>
      </div>
      <table>
        <thead>
          <tr>
            <th scope="col">{{ nested ? t("子字段", "Field") : t("工具参数", "Tool parameter") }}</th>
            <th scope="col">{{ t("类型", "Type") }}</th>
            <th scope="col">{{ t("默认值", "Default") }}</th>
            <th scope="col">{{ t("说明与约束", "Description and constraints") }}</th>
          </tr>
        </thead>
        <tbody>
          <template v-for="row in rows" :key="row.name">
            <tr class="field" :class="{ disabled: row.status === 'excluded' }">
              <th scope="row">
                <code>{{ row.name }}</code>
                <span class="status" :class="row.status">{{ labels[row.status] }}</span>
              </th>
              <td class="types">
                <code v-for="type in row.types" :key="type">{{ type }}</code>
              </td>
              <td class="default">
                <span>{{ t("默认值", "Default") }}</span>
                <code v-if="row.defaultText !== undefined">{{ row.defaultText }}</code>
                <span v-else class="missing">—</span>
              </td>
              <td class="notes">
                <div v-if="row.description">{{ row.description }}</div>
                <div v-if="mode === row.name" class="modes" role="group" :aria-label="mode">
                  <button v-for="option in [undefined, ...schema.properties[mode].enum]" :key="String(option)"
                    :aria-pressed="selected === option" @click="selected = option">
                    {{ option === undefined ? t("查看全部", "Show all") : option }}
                  </button>
                </div>
                <div v-else-if="row.values.length" class="values">
                  <code v-for="value in row.values" :key="value">{{ value }}</code>
                </div>
                <div v-for="hint in row.hints" :key="hint">{{ hint }}</div>
                <div v-if="row.limits.length" class="limits">{{ row.limits.join(" · ") }}</div>
                <button v-if="row.children" :aria-expanded="expanded.includes(row.name)" @click="toggle(row.name)">
                  <span aria-hidden="true">›</span>
                  {{ t("子字段", "Fields") }} ({{ Object.keys(row.children.properties).length }})
                </button>
                <span v-if="!row.description && !row.hints.length && !row.values.length && !row.limits.length && !row.children" class="missing">—</span>
              </td>
            </tr>
            <tr v-if="row.children && expanded.includes(row.name)" class="children">
              <td colspan="4"><ToolParameters :schema="row.children" nested /></td>
            </tr>
          </template>
        </tbody>
      </table>
    </template>
  </div>
</template>

<style scoped>
.parameters { container-type: inline-size; font-size: 14px; line-height: 1.6; overflow-wrap: anywhere; }
code { font: 13px/1.55 var(--vp-font-family-mono); }
.empty, .modes, .alternatives, .values { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }
.empty { justify-content: center; padding: 48px 18px; gap: 12px; color: var(--vp-c-text-2); }
.empty code { color: var(--vp-c-brand-1); background: var(--vp-c-brand-soft); border-radius: 9px; padding: 7px 10px; }
.alternatives { padding: 12px 18px; border-bottom: 1px solid var(--vp-c-divider); font-size: 13px; }
.modes button, .values code, .alternatives code { border: 1px solid var(--vp-c-divider); border-radius: 5px; padding: 1px 7px; font: 12px/1.65 var(--vp-font-family-mono); }
.modes button { padding: 3px 9px; }
.modes button:hover, .modes button[aria-pressed="true"] { background: var(--vp-c-brand-soft); color: var(--vp-c-brand-1); border-color: var(--vp-c-brand-1); }
table { width: 100%; border-collapse: collapse; table-layout: fixed; text-align: left; }
th, td { text-align: left; padding: 16px 18px; vertical-align: top; }
thead th { padding-block: 10px; font-weight: 600; background: var(--vp-c-bg-soft); font-size: 13px; color: var(--vp-c-text-2); }
thead th:nth-child(1) { width: 25%; }
thead th:nth-child(2) { width: 17%; }
thead th:nth-child(3) { width: 15%; }
tr + tr, tbody { border-top: 1px solid var(--vp-c-divider); }
th code { display: block; font-weight: 600; font-size: 14px; }
.status { display: block; width: fit-content; margin-top: 5px; font-weight: 500; font-size: 12px; color: var(--vp-c-text-3); }
.required, .conditional, .alternative, .exclusive { color: var(--vp-c-brand-1); font-weight: 600; }
.required::before { content: ""; display: inline-block; width: 6px; height: 6px; background: currentColor; border-radius: 50%; margin: 0 5px 2px 0; }
.types code { display: inline-block; margin: 0 4px 4px 0; padding: 1px 6px; border-radius: 5px; background: var(--vp-c-brand-soft); color: var(--vp-c-brand-1); font-size: 12px; }
.default > span:first-child { display: none; }
.notes { font-size: 13px; }
.notes > * + * { margin-top: 6px; }
.limits, .missing, .disabled { color: var(--vp-c-text-3); }
.limits { font-size: 12px; }
.notes button[aria-expanded] { color: var(--vp-c-brand-1); font-weight: 600; }
.notes button span { display: inline-block; margin-right: 4px; font-size: 17px; line-height: 1; }
.notes button[aria-expanded="true"] span { transform: rotate(90deg); }
.children > td { padding: 0 0 0 20px; background: var(--vp-c-bg-alt); }
.children .parameters { background: var(--vp-c-bg); border-left: 2px solid var(--vp-c-brand-1); }
@container (max-width: 740px) {
  table, tbody, .children, .children > td { display: block; }
  thead { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
  tbody { border: 0; }
  .field { display: flex; flex-wrap: wrap; gap: 8px 14px; padding: 14px; align-items: baseline; }
  .field > * { padding: 0; }
  .field th { width: 100%; display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
  .status { margin: 0; flex-shrink: 0; }
  .types code { margin-bottom: 0; }
  .default > span:first-child { display: inline; font-size: 12px; color: var(--vp-c-text-2); margin-right: 6px; }
  .notes { width: 100%; }
  .notes:has(> .missing) { display: none; }
  .children > td { padding-left: 10px; }
}
</style>
