import { useEditorBack } from "../mobile/back-layers.tsx";
import { useMobileLayout } from "../mobile/context.ts";
import { useEffect, useRef, useState } from "react";
import { errorText, translator } from "../../../client/src/i18n.ts";
import type { AgentView, StudioState } from "../../../client/src/protocol.ts";
import {
  changedTaskSettings,
  type TaskAgentType,
  taskSettings,
} from "../../../client/src/tasks.ts";
import { formatDate, useResource } from "../resources.ts";
import { useDesktopEditor } from "../desktop-navigation.tsx";
import {
  defaultTaskTrigger,
  taskSettingsDraft,
  toRuntimeSettings,
} from "./settings-draft.ts";
import TaskSettingsFields from "./settings.tsx";
import NumberField from "../number-field.tsx";
import {
  projectInputUpdates,
  type ConnectorView,
} from "../../../client/src/connectors.ts";
import "./tasks.css";

export default function TaskEditor({
  agent,
  state,
  onCreated,
  onEditingChange,
  initialTrigger = "event",
}: {
  agent?: AgentView;
  state: StudioState;
  onCreated: (agentName: string) => void;
  onEditingChange?: (editing: boolean) => void;
  initialTrigger?: TaskAgentType;
}) {
  const requestResource = useResource();
  const mobile = useMobileLayout();
  const language = state.settings.language;
  const t = translator(language);
  const agentName = agent?.agent_name;
  const create = !agentName;
  const agentType =
    agent && agent.agent_type !== "chat" ? agent.agent_type : initialTrigger;
  const completed = agent?.waiting_reason === "completed";
  const canReschedule =
    agentType === "interval" &&
    agent?.status !== "active" &&
    Boolean(agent?.next_trigger_at);
  const [name, setName] = useState("");
  const [projectName, setProjectName] = useState("");
  const [createdAgentName, setCreatedAgentName] = useState<string>();
  const [content, setContent] = useState("");
  const [nextDelay, setNextDelay] = useState("");
  const [baseline, setBaseline] = useState(() => agent && taskSettings(agent));
  const [settings, setSettings] = useState(() =>
    taskSettingsDraft(baseline, agentType),
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [saved, setSaved] = useState<"settings" | "create" | null>(null);
  const originalSettings = taskSettingsDraft(baseline, agentType);
  const dirty =
    !!name ||
    !!projectName ||
    !!content ||
    !!nextDelay ||
    JSON.stringify(settings) !== JSON.stringify(originalSettings);
  useEffect(() => {
    onEditingChange?.(dirty || busy);
  }, [busy, dirty, onEditingChange]);
  useEffect(() => () => onEditingChange?.(false), [onEditingChange]);
  useDesktopEditor("tasks", state.activePage === "tasks" && (dirty || busy), {
    dirty,
    saving: busy,
    leave: () => {
      setName("");
      setProjectName("");
      setContent("");
      setNextDelay("");
      setSettings(originalSettings);
      setError(null);
    },
  });
  useEditorBack(dirty || busy, dirty, busy);
  const live = useRef(false);
  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
    };
  }, []);
  const save = async (section: "settings" | "create") => {
    if (busy) return;
    setBusy(true);
    setError(null);
    setSaved(null);
    try {
      if (!agentName) {
        const result = createdAgentName
          ? { agent_name: createdAgentName }
          : await requestResource<{ agent_name: string }>({
              type: "task",
              action: "create",
              agent_type: settings.trigger.type,
              agent_name: name,
              task_description: content,
              ...(projectName.trim() && settings.trigger.type === "event"
                ? { project_name: projectName.trim() }
                : {}),
              settings: {
                ...toRuntimeSettings(settings),
                ...(settings.trigger.type === "interval"
                  ? { first_delay_minutes: settings.trigger.firstDelayMinutes }
                  : {}),
              },
            });
        if (live.current) setCreatedAgentName(result.agent_name);
        if (projectName.trim() && settings.trigger.type === "event") {
          const sources = await requestResource<{ items: ConnectorView[] }>({
            type: "connector",
            action: "list",
          });
          for (const update of projectInputUpdates(
            sources.items,
            result.agent_name,
          ))
            await requestResource(update);
        }
        if (live.current) onCreated(result.agent_name);
      } else if (section === "settings" && baseline) {
        const updated = toRuntimeSettings(settings, baseline);
        const changes = {
          ...changedTaskSettings(baseline, updated),
          ...(nextDelay !== ""
            ? { next_delay_minutes: Number(nextDelay) }
            : {}),
        };
        if (Object.keys(changes).length)
          await requestResource({
            type: "task",
            action: "update",
            agent_name: agentName,
            settings: changes,
          });
        if (live.current) {
          setBaseline(updated);
          setNextDelay("");
          setSaved(section);
        }
      }
    } catch (reason) {
      if (live.current) setError(reason);
    } finally {
      if (live.current) setBusy(false);
    }
  };
  const description = (
    <label className="task-field">
      <span>{t("taskTab")}</span>
      <textarea
        required
        rows={7}
        maxLength={100000}
        value={content}
        placeholder={t("taskDescriptionPlaceholder")}
        onChange={(event) => {
          setContent(event.target.value);
          setSaved(null);
        }}
      />
    </label>
  );
  const fields = (
    <TaskSettingsFields
      create={create}
      value={settings}
      project={Boolean(agent?.project_name || projectName.trim())}
      timezone={state.clientInfo?.timezone ?? null}
      language={language}
      onChange={(value) => {
        setSettings(value);
        setSaved(null);
      }}
    />
  );
  const footer = (section: "settings" | "create") => (
    <footer>
      <span role="status">{saved === section ? t("taskSaved") : ""}</span>
      <button
        className="primary"
        disabled={
          busy ||
          (section === "create" ? !name.trim() || !content.trim() : !baseline)
        }
      >
        {t(
          busy
            ? "taskSaving"
            : section === "create"
              ? createdAgentName
                ? "projectRetryInputs"
                : "taskCreate"
              : "flowSaveSettings",
        )}
      </button>
    </footer>
  );
  return (
    <div className="task-editor">
      {error != null && (
        <div className="task-editor-error" role="alert">
          {createdAgentName && <p>{t("projectInputsIncomplete")}</p>}
          {errorText(error, language)}
          {agent && (
            <button
              type="button"
              className="subtle"
              disabled={busy}
              onClick={() => {
                setError(null);
                setSaved(null);
                const value = taskSettings(agent);
                setBaseline(value);
                setSettings(taskSettingsDraft(value, agentType));
                setNextDelay("");
              }}
            >
              {t("taskReload")}
            </button>
          )}
        </div>
      )}
      {agentType === "interval" && agent && (
        <p className="task-hint">
          {completed &&
            `${t("taskCompleted")} ${agent.last_completed_at ? formatDate(agent.last_completed_at, language) : ""}`}
          {agent.retry_at &&
            `${t("flowRetryAt")} ${formatDate(agent.retry_at, language)}`}
          {agent.next_trigger_at &&
            `${t("flowNextAt")} ${formatDate(agent.next_trigger_at, language)}`}
        </p>
      )}
      {create ? (
        <form
          onSubmit={(event) => {
            event.preventDefault();
            void save("create");
          }}
        >
          <fieldset disabled={busy || Boolean(createdAgentName)}>
            {settings.trigger.type === "event" && (
              <label className="task-field">
                <span>{t("taskProject")}</span>
                <input
                  value={projectName}
                  maxLength={67}
                  placeholder={t("taskProjectPlaceholder")}
                  onChange={(event) => {
                    const value = event.target.value;
                    setProjectName(value);
                    if (!projectName.trim() && value.trim())
                      setSettings((current) => ({
                        ...current,
                        trigger: defaultTaskTrigger("event", true),
                      }));
                    else if (!value.trim())
                      setSettings((current) => ({
                        ...current,
                        pathKeywords: undefined,
                      }));
                    if (!name || name.startsWith("auto_project_"))
                      setName(value ? `auto_project_${value}` : "");
                  }}
                />
                <small>{t("taskProjectHint")}</small>
              </label>
            )}
            <label className="task-field">
              <span>{t("taskName")}</span>
              <input
                autoFocus={!mobile}
                required
                maxLength={80}
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="tech_news"
              />
            </label>
            {description}
            {fields}
          </fieldset>
          {footer("create")}
        </form>
      ) : (
        <form
          onSubmit={(event) => {
            event.preventDefault();
            void save("settings");
          }}
        >
          <fieldset disabled={busy || completed}>
            {fields}
            {(canReschedule || nextDelay !== "") && (
              <label className="task-field">
                <span>{t("taskNextDelay")}</span>
                <NumberField
                  unit={t("durationMinutes")}
                  min="0"
                  max="2147483647"
                  value={nextDelay}
                  onChange={(event) => {
                    setNextDelay(event.target.value);
                    setSaved(null);
                  }}
                />
              </label>
            )}
          </fieldset>
          {!completed && footer("settings")}
        </form>
      )}
      {agent?.status === "active" && (
        <p className="task-hint">
          {t(agent.enabled ? "taskChangesHint" : "taskPauseHint")}
        </p>
      )}
    </div>
  );
}
