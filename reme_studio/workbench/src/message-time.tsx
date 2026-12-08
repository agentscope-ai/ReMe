import { useEffect, useMemo, useState } from "react";
import { translator, type Language } from "../../client/src/i18n.ts";
import { useBackLayer } from "./mobile/back-layers.tsx";
import { messageDate, messageTime } from "./time.ts";
import "./message-time.css";

/** Refresh calendar labels after midnight, sleep, or a device timezone change. */
export function useCalendarTime(active: boolean) {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    if (!active) return;
    const refresh = () => setNow(new Date());
    refresh();
    const timer = setInterval(refresh, 60_000);
    window.addEventListener("focus", refresh);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      clearInterval(timer);
      window.removeEventListener("focus", refresh);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [active]);
  return now;
}

/** Short by default; the full instant is also available to touch and keyboard users. */
export default function MessageTime({
  value,
  language,
  format = "short",
}: {
  value?: string | null;
  language: Language;
  format?: "short" | "date";
}) {
  const [expanded, setExpanded] = useState(false);
  const offset = messageDate(value)?.getTimezoneOffset();
  const time = useMemo(
    () => messageTime(value, language),
    [value, language, offset],
  );
  useBackLayer(expanded, "menu", () => setExpanded(false));
  if (!time)
    return (
      <span className="message-time-unknown">
        {translator(language)("timelineUndated")}
      </span>
    );
  return (
    <button
      type="button"
      className="message-time"
      aria-expanded={expanded}
      aria-label={time.full}
      title={time.full}
      onClick={(event) => {
        event.stopPropagation();
        setExpanded(!expanded);
      }}
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.stopPropagation();
          setExpanded(false);
        }
      }}
    >
      <time dateTime={time.dateTime}>
        {expanded ? time.full : time[format]}
      </time>
    </button>
  );
}
