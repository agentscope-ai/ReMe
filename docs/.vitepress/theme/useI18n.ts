import { tabRoute } from "../routes.mjs";
import { computed } from "vue";
import { useData, withBase } from "vitepress";
import { defaultLanguage, messages } from "../i18n/index.mjs";

type Language = keyof typeof messages;

export function useI18n() {
  const { localeIndex } = useData();
  const lang = computed<Language>(() => localeIndex.value === "root" ? defaultLanguage : localeIndex.value as Language);
  const text = computed(() => messages[lang.value]);
  const url = (page: string) => withBase(`/${lang.value}/${tabRoute(page)}`);
  return { lang, text, url };
}
