import {
  Bitcoin,
  BookOpen,
  Clock,
  Code,
  Droplet,
  Gem,
  MessageSquare,
  Monitor,
  Newspaper,
  Plug,
  TrendingUp,
  type LucideIcon,
} from "lucide-react";
import { translator, type Language } from "../../../client/src/i18n.ts";
import { runtimeLabel } from "../tasks/runtime-label.ts";
import type { ConnectorView } from "../../../client/src/wire.ts";

type Rect = { left: number; top: number; width: number; height: number };

/** Keep HTML markers and the SVG aligned under zoom, scrolling and folding. */
export function flowAnchor(
  target: Rect,
  origin: Rect,
  size: { width: number; height: number },
) {
  return {
    x:
      (target.left + target.width / 2 - origin.left) /
      (origin.width / size.width || 1),
    y:
      (target.top + target.height / 2 - origin.top) /
      (origin.height / size.height || 1),
  };
}

export function sourceIcon(
  source: Pick<ConnectorView, "source_id" | "trigger_type">,
): LucideIcon {
  if (source.trigger_type === "time") return Clock;
  const id = source.source_id;
  if (id.includes("screen")) return Monitor;
  if (id.includes("codex")) return MessageSquare;
  if (id.includes("claude")) return Code;
  if (
    ["auto_dream_personal", "auto_dream_procedural", "auto_dream_wiki"].some(
      (name) => id === `preset:${name}_cron`,
    )
  )
    return BookOpen;
  if (id.includes("news")) return Newspaper;
  if (id.includes("gold_quotes")) return Gem;
  if (id.includes("oil_quotes")) return Droplet;
  if (id.includes("btc_quotes")) return Bitcoin;
  if (id.includes("quotes")) return TrendingUp;
  return Plug;
}

/** Short labels apply only to built-in descriptions; user-assigned names win. */
export function sourceLabel(
  source: Pick<ConnectorView, "source_id" | "name">,
  language: Language,
): string {
  if (source.source_id === `time:${source.name}`)
    return runtimeLabel(source.name, translator(language));
  const presets = {
    "preset:screen_capture_cron": [
      "Collect desktop screenshots.",
      "flowScreenSource",
    ],
    "preset:codex_dialogue_cron": [
      "Collect new Codex user messages, progress and final answers.",
      "flowCodexSource",
    ],
    "preset:claude_code_dialogue_cron": [
      "Collect new Claude Code user messages, progress and final answers.",
      "flowClaudeSource",
    ],
    "preset:finance_news_cron": [
      "Download new CLS financial news.",
      "flowNewsSource",
    ],
    "preset:gold_quotes_cron": ["Download spot gold quotes.", "flowGoldSource"],
    "preset:oil_quotes_cron": [
      "Download WTI crude oil quotes.",
      "flowOilSource",
    ],
    "preset:nasdaq_quotes_cron": [
      "Download Nasdaq Composite quotes.",
      "flowNasdaqSource",
    ],
    "preset:btc_quotes_cron": ["Download BTC/USDT quotes.", "flowBtcSource"],
    "preset:auto_dream_personal_cron": [
      "Deliver changed auto_memory daily records to Personal memory.",
      "flowPersonalMemorySource",
    ],
    "preset:auto_dream_procedural_cron": [
      "Deliver changed auto_memory daily records to Procedural memory.",
      "flowProceduralMemorySource",
    ],
    "preset:auto_dream_wiki_cron": [
      "Deliver changed auto_memory daily records to Wiki memory.",
      "flowWikiMemorySource",
    ],
  } as const;
  const preset = presets[source.source_id as keyof typeof presets];
  return preset && source.name === preset[0]
    ? translator(language)(preset[1])
    : source.name;
}
