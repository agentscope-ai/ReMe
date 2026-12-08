import { translator, type Language } from "../../client/src/i18n.ts";

export function messageDate(value?: string | null): Date | null {
  if (
    !value ||
    !/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})$/i.test(
      value,
    )
  )
    return null;
  const calendarDay = value.slice(0, 10);
  const calendar = new Date(`${calendarDay}T00:00:00Z`);
  if (
    !Number.isFinite(calendar.getTime()) ||
    calendar.toISOString().slice(0, 10) !== calendarDay
  )
    return null;
  const date = new Date(value);
  return Number.isFinite(date.getTime()) ? date : null;
}

export function localDay(date: Date): string {
  if (!Number.isFinite(date.getTime())) return "";
  return [
    date.getFullYear(),
    String(date.getMonth() + 1).padStart(2, "0"),
    String(date.getDate()).padStart(2, "0"),
  ].join("-");
}

export function messageDay(value?: string | null): string | null {
  const date = messageDate(value);
  return date ? localDay(date) : null;
}

export function dayCaption(date: Date, language: Language, now: Date): string {
  const t = translator(language);
  const day = localDay(date);
  const yesterday = new Date(
    now.getFullYear(),
    now.getMonth(),
    now.getDate() - 1,
  );
  const relative =
    day === localDay(now)
      ? t("today")
      : day === localDay(yesterday)
        ? t("yesterday")
        : null;
  const caption = new Intl.DateTimeFormat(language === "zh" ? "zh-CN" : "en", {
    year: date.getFullYear() !== now.getFullYear() ? "numeric" : undefined,
    month: "short",
    day: "numeric",
    weekday: relative ? undefined : "short",
  }).format(date);
  return relative ? `${relative} · ${caption}` : caption;
}

export function messageTime(
  value: string | null | undefined,
  language: Language,
) {
  const date = messageDate(value);
  if (!date) return null;
  const locale = language === "zh" ? "zh-CN" : "en";
  const clock = {
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  } as const;
  return {
    dateTime: date.toISOString(),
    short: new Intl.DateTimeFormat(locale, clock).format(date),
    date: new Intl.DateTimeFormat(locale, {
      ...clock,
      year: "numeric",
      month: "short",
      day: "numeric",
    }).format(date),
    full: new Intl.DateTimeFormat(locale, {
      ...clock,
      year: "numeric",
      month: "short",
      day: "numeric",
      weekday: "short",
      second: "2-digit",
      timeZoneName: "longOffset",
    }).format(date),
  };
}
