import { useId } from "react";
import { Plus, Trash2 } from "lucide-react";
import { type Language, translator } from "../../../client/src/i18n.ts";
import { Switch } from "../ui.tsx";
import SelectField from "../select-field.tsx";
import NumberField from "../number-field.tsx";
import TemporalField from "../mobile/temporal-field.tsx";
import {
  changeSchedulePreset,
  scheduleAtTime,
  defaultTaskTrigger,
  defaultNotifyWindows,
  parseScheduleTime,
  type ScheduleDraft,
  type TaskSettingsDraft,
} from "./settings-draft.ts";

type Translate = ReturnType<typeof translator>;
const triggerLabels = {
  time: "taskTimeTrigger",
  event: "taskEventTrigger",
  interval: "taskIntervalTrigger",
} as const;

function ScheduleFields({
  value,
  onChange,
  timezone,
  language,
}: {
  value: ScheduleDraft;
  onChange: (schedule: ScheduleDraft) => void;
  timezone: string | null;
  language: Language;
}) {
  const t = translator(language);
  const id = useId();
  const { preset, schedule } = value;
  return (
    <div className="task-field">
      <label htmlFor={id}>{t("taskSchedule")}</label>
      <div className="task-field-row">
        <SelectField
          id={id}
          label={t("taskSchedule")}
          value={preset}
          options={[
            { value: "daily", label: t("taskDaily") },
            { value: "weekdays", label: t("taskWeekdays") },
            { value: "hourly", label: t("taskHourly") },
            { value: "custom", label: t("taskCustomSchedule") },
          ]}
          onChange={(preset) => onChange(changeSchedulePreset(value, preset))}
        />
        {(preset === "daily" || preset === "weekdays") && (
          <TemporalField
            type="time"
            label={t("taskTime")}
            language={language}
            required
            value={parseScheduleTime(schedule)?.time ?? ""}
            onChange={(time) =>
              onChange({
                preset,
                schedule: scheduleAtTime(preset, time),
              })
            }
          />
        )}
      </div>
      {preset === "custom" && (
        <input
          aria-label={t("taskScheduleExpression")}
          value={schedule}
          required
          placeholder="0 8 * * *"
          onChange={(event) =>
            onChange({ preset, schedule: event.target.value })
          }
        />
      )}
      <small>
        {t("taskTimezone", { timezone: timezone ?? t("taskSystemTimezone") })}
      </small>
    </div>
  );
}

function EventFields({
  trigger,
  onChange,
  t,
}: {
  trigger: Extract<TaskSettingsDraft["trigger"], { type: "event" }>;
  onChange: (
    trigger: Extract<TaskSettingsDraft["trigger"], { type: "event" }>,
  ) => void;
  t: Translate;
}) {
  const batching = trigger.batching;
  return (
    <>
      <p className="task-hint">{t("taskEventsHint")}</p>
      <label className="task-field-row">
        <span>{t("taskBatchTrigger")}</span>
        <Switch
          checked={Boolean(batching)}
          onCheckedChange={(enabled) =>
            onChange({
              ...trigger,
              batching: enabled
                ? { pending_turns_threshold: 20, max_interval_hours: 6 }
                : null,
            })
          }
        />
      </label>
      {batching ? (
        <>
          <p className="task-hint">{t("taskBatchHint")}</p>
          <label className="task-field">
            <span>{t("taskPendingTurns")}</span>
            <NumberField
              unit={t("taskQATurnUnit")}
              min="0"
              step="1"
              required
              value={batching.pending_turns_threshold}
              onChange={(event) =>
                onChange({
                  ...trigger,
                  batching: {
                    ...batching,
                    pending_turns_threshold: Number(event.target.value),
                  },
                })
              }
            />
          </label>
          <label className="task-field">
            <span>{t("taskMaxIntervalHours")}</span>
            <NumberField
              unit={t("durationHours")}
              min="0.01"
              step="any"
              required
              value={batching.max_interval_hours}
              onChange={(event) =>
                onChange({
                  ...trigger,
                  batching: {
                    ...batching,
                    max_interval_hours: Number(event.target.value),
                  },
                })
              }
            />
          </label>
        </>
      ) : (
        <label className="task-field">
          <span>{t("taskMinInterval")}</span>
          <NumberField
            unit={t("durationSeconds")}
            inputMode="decimal"
            min="0"
            step="any"
            required
            value={trigger.minIntervalSeconds}
            onChange={(event) =>
              onChange({
                ...trigger,
                minIntervalSeconds: Number(event.target.value),
              })
            }
          />
        </label>
      )}
    </>
  );
}

export default function TaskSettingsFields({
  create,
  project = false,
  value,
  onChange,
  timezone,
  language,
}: {
  create: boolean;
  project?: boolean;
  value: TaskSettingsDraft;
  onChange: (value: TaskSettingsDraft) => void;
  timezone: string | null;
  language: Language;
}) {
  const t = translator(language);
  const triggerId = useId();
  const { trigger, enabled, notify_windows: notifyWindows } = value;
  const patch = (settings: Partial<TaskSettingsDraft>) =>
    onChange({ ...value, ...settings });
  return (
    <>
      <div className="task-field">
        <label htmlFor={triggerId}>{t("taskTriggers")}</label>
        {create ? (
          <SelectField
            id={triggerId}
            label={t("taskTriggers")}
            value={trigger.type}
            options={[
              { value: "time", label: t("taskTimeTrigger") },
              { value: "event", label: t("taskEventTrigger") },
              { value: "interval", label: t("taskIntervalTrigger") },
            ]}
            onChange={(type) => patch({ trigger: defaultTaskTrigger(type) })}
          />
        ) : (
          <input
            id={triggerId}
            readOnly
            value={t(triggerLabels[trigger.type])}
          />
        )}
      </div>
      {trigger.type === "time" ? (
        <ScheduleFields
          value={trigger.schedule}
          onChange={(schedule) =>
            patch({ trigger: { type: "time", schedule } })
          }
          timezone={timezone}
          language={language}
        />
      ) : trigger.type === "event" ? (
        <EventFields
          trigger={trigger}
          onChange={(next) => patch({ trigger: next })}
          t={t}
        />
      ) : (
        <>
          {create && (
            <label className="task-field">
              <span>{t("taskFirstDelay")}</span>
              <NumberField
                unit={t("durationMinutes")}
                min="0"
                max="2147483647"
                required
                value={trigger.firstDelayMinutes}
                onChange={(event) =>
                  patch({
                    trigger: {
                      ...trigger,
                      firstDelayMinutes: Number(event.target.value),
                    },
                  })
                }
              />
            </label>
          )}
          <label className="task-switch">
            <span>{t("taskRunOnce")}</span>
            <Switch
              checked={trigger.intervalMinutes === null}
              onCheckedChange={(once) =>
                patch({
                  trigger: { ...trigger, intervalMinutes: once ? null : 15 },
                })
              }
            />
          </label>
          {trigger.intervalMinutes !== null && (
            <label className="task-field">
              <span>{t("taskRepeatInterval")}</span>
              <NumberField
                unit={t("durationMinutes")}
                min="1"
                max="2147483647"
                required
                value={trigger.intervalMinutes}
                onChange={(event) =>
                  patch({
                    trigger: {
                      ...trigger,
                      intervalMinutes: Number(event.target.value),
                    },
                  })
                }
              />
            </label>
          )}
        </>
      )}
      {project && trigger.type === "event" && (
        <label className="task-field">
          <span>{t("taskPathKeywords")}</span>
          <textarea
            rows={3}
            value={value.pathKeywords ?? ""}
            placeholder="workspace/ReMe"
            onChange={(event) =>
              patch({
                pathKeywords: event.target.value,
              })
            }
          />
          <small>{t("taskPathKeywordsHint")}</small>
        </label>
      )}
      <label className="task-switch">
        <span>{t("taskEnabled")}</span>
        <Switch
          checked={enabled}
          onCheckedChange={(enabled) => patch({ enabled })}
        />
      </label>
      <label className="task-switch">
        <span>{t("taskLimitNotifications")}</span>
        <Switch
          checked={notifyWindows.length > 0}
          onCheckedChange={(limited) =>
            patch({
              notify_windows: limited ? defaultNotifyWindows() : [],
            })
          }
        />
      </label>
      {notifyWindows.length > 0 && (
        <div className="task-notify-windows">
          {notifyWindows.map((window, index) => (
            <div className="task-notify-window" key={index}>
              {(["start", "end"] as const).map((key) => (
                <div className="task-field" key={key}>
                  <label htmlFor={`${triggerId}-${index}-${key}`}>
                    {t(key === "start" ? "taskWindowStart" : "taskWindowEnd")}
                  </label>
                  <TemporalField
                    id={`${triggerId}-${index}-${key}`}
                    type="time"
                    label={t(
                      key === "start" ? "taskWindowStart" : "taskWindowEnd",
                    )}
                    language={language}
                    required
                    value={window[key]}
                    onChange={(time) =>
                      patch({
                        notify_windows: notifyWindows.map((item, position) =>
                          position === index ? { ...item, [key]: time } : item,
                        ),
                      })
                    }
                  />
                </div>
              ))}
              <button
                type="button"
                className="icon-button"
                aria-label={t("taskRemoveWindow", { index: index + 1 })}
                title={t("taskRemoveWindow", { index: index + 1 })}
                onClick={() =>
                  patch({
                    notify_windows: notifyWindows.filter(
                      (_, position) => position !== index,
                    ),
                  })
                }
              >
                <Trash2 size={16} aria-hidden />
              </button>
            </div>
          ))}
          <button
            type="button"
            className="task-add-window"
            onClick={() =>
              patch({
                notify_windows: [...notifyWindows, { start: "", end: "" }],
              })
            }
          >
            <Plus size={16} aria-hidden />
            {t("taskAddWindow")}
          </button>
        </div>
      )}
    </>
  );
}
