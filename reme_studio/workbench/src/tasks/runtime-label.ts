import type { TranslationKey, translator } from "../../../client/src/i18n.ts";

const labels = new Map<string, TranslationKey>([
  ["auto_project", "runtimeAutoProject"],
  ["auto_memory", "runtimeAutoMemory"],
  ["auto_fin", "runtimeAutoFin"],
  ["notebook_follow_up", "runtimeNotebookFollowUp"],
  ["tech_news", "runtimeTechNews"],
  ["auto_dream_personal", "runtimeAutoDreamPersonal"],
  ["auto_dream_procedural", "runtimeAutoDreamProcedural"],
  ["auto_dream_wiki", "runtimeAutoDreamWiki"],
]);

export function runtimeLabel(id: string, t: ReturnType<typeof translator>) {
  const key = labels.get(id);
  return key ? t(key) : id;
}
