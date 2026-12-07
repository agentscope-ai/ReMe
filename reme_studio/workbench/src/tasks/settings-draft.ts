import type { ProactiveRuntimeSettings } from "../../../client/src/tasks.ts";

const schedulePresets = {
  daily: "0 8 * * *",
  weekdays: "0 8 * * 1-5",
  hourly: "0 * * * *",
};

type ClockPreset = "daily" | "weekdays";
export type SchedulePreset = keyof typeof schedulePresets | "custom";

export type ScheduleDraft = {
  preset: SchedulePreset;
  schedule: string;
};

export type TaskTrigger =
  | {
      type: "event";
      minIntervalSeconds: number;
      batching?: ProactiveRuntimeSettings["event_trigger"];
    }
  | { type: "time"; schedule: ScheduleDraft }
  | {
      type: "interval";
      firstDelayMinutes: number;
      intervalMinutes: number | null;
    };

export type TaskSettingsDraft = Pick<
  ProactiveRuntimeSettings,
  "enabled" | "notify_windows"
> & { trigger: TaskTrigger; pathKeywords?: string };

export function defaultNotifyWindows(): ProactiveRuntimeSettings["notify_windows"] {
  return [
    { start: "09:00", end: "12:00" },
    { start: "14:00", end: "23:00" },
  ];
}

const defaultSettings: ProactiveRuntimeSettings = {
  enabled: true,
  schedule: null,
  min_trigger_interval_seconds: 0,
  event_trigger: null,
  path_keywords: [],
  notify_windows: defaultNotifyWindows(),
};

export function parseScheduleTime(
  schedule: string,
): { preset: ClockPreset; time: string } | undefined {
  const match = /^([0-5]?\d)\s+([01]?\d|2[0-3])\s+\*\s+\*\s+(\*|1-5)$/.exec(
    schedule.trim(),
  );
  if (!match) return;
  const [, minute, hour, days] = match;
  return {
    preset: days === "*" ? "daily" : "weekdays",
    time: `${hour.padStart(2, "0")}:${minute.padStart(2, "0")}`,
  };
}

export function changeSchedulePreset(
  schedule: ScheduleDraft,
  preset: SchedulePreset,
): ScheduleDraft {
  return {
    preset,
    schedule: preset === "custom" ? schedule.schedule : schedulePresets[preset],
  };
}

export function scheduleAtTime(preset: ClockPreset, time: string): string {
  if (!time) return "";
  const [hour, minute] = time.split(":");
  return `${Number(minute)} ${Number(hour)} * * ${preset === "daily" ? "*" : "1-5"}`;
}

export function defaultTaskTrigger(
  type: TaskTrigger["type"],
  project = false,
): TaskTrigger {
  if (type === "interval")
    return { type, firstDelayMinutes: 0, intervalMinutes: null };
  return type === "event"
    ? {
        type,
        minIntervalSeconds: defaultSettings.min_trigger_interval_seconds,
        ...(project
          ? { batching: { pending_turns_threshold: 20, max_interval_hours: 6 } }
          : {}),
      }
    : { type, schedule: { preset: "daily", schedule: schedulePresets.daily } };
}

export function taskSettingsDraft(
  settings?: ProactiveRuntimeSettings,
  agentType: TaskTrigger["type"] = "event",
): TaskSettingsDraft {
  const { schedule, min_trigger_interval_seconds, enabled, notify_windows } =
    settings ?? defaultSettings;
  const shared = {
    enabled,
    ...(settings?.path_keywords !== undefined
      ? { pathKeywords: settings.path_keywords.join("\n") }
      : {}),
    notify_windows: notify_windows.map((window) => ({ ...window })),
  };
  if (!settings) return { ...shared, trigger: defaultTaskTrigger(agentType) };
  if (agentType === "interval")
    return {
      ...shared,
      trigger: {
        type: "interval",
        firstDelayMinutes: 0,
        intervalMinutes: settings.interval_minutes ?? null,
      },
    };
  if (agentType === "event")
    return {
      ...shared,
      trigger: {
        type: "event",
        minIntervalSeconds: min_trigger_interval_seconds,
        batching: settings.event_trigger ?? null,
      },
    };
  if (schedule === null)
    throw new Error("Time-triggered tasks require a schedule");
  const preset =
    schedule.trim() === schedulePresets.hourly
      ? "hourly"
      : (parseScheduleTime(schedule)?.preset ?? "custom");
  return {
    ...shared,
    trigger: { type: "time", schedule: { preset, schedule } },
  };
}

export function toRuntimeSettings(
  { trigger, pathKeywords, ...shared }: TaskSettingsDraft,
  baseline: ProactiveRuntimeSettings = defaultSettings,
): ProactiveRuntimeSettings {
  return {
    ...shared,
    ...(trigger.type === "event" && pathKeywords !== undefined
      ? {
          path_keywords: pathKeywords
            .split("\n")
            .map((line) => line.trim())
            .filter(Boolean),
        }
      : {}),
    schedule: trigger.type === "time" ? trigger.schedule.schedule : null,
    event_trigger: trigger.type === "event" ? (trigger.batching ?? null) : null,
    min_trigger_interval_seconds:
      trigger.type === "event"
        ? trigger.batching
          ? 0
          : trigger.minIntervalSeconds
        : baseline.min_trigger_interval_seconds,
    ...(trigger.type === "interval"
      ? { interval_minutes: trigger.intervalMinutes }
      : {}),
  };
}
