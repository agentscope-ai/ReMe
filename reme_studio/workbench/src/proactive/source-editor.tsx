import { useMobileBack, useEditorBack } from "../mobile/back-layers.tsx";
import { useDesktopEditor } from "../desktop-navigation.tsx";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { ArrowUpRight, LoaderCircle } from "lucide-react";
import type { ConnectorView, AgentView } from "../../../client/src/wire.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import type { ConnectorRequest } from "../../../client/src/connectors.ts";
import { translator, errorText } from "../../../client/src/i18n.ts";
import { runtimeLabel } from "../tasks/runtime-label.ts";
import { formatDate, useResource } from "../resources.ts";
import { Facts, TraceDetails } from "./details.tsx";
import { parseScheduleTime } from "../tasks/settings-draft.ts";

export default function SourceEditor({
  state,
  source,
  agents,
  onSave,
  onTask,
  onCreateTime,
  onDirtyChange,
  onDiscard,
}: {
  state: StudioState;
  source?: ConnectorView;
  agents: AgentView[];
  onSave: (id: string) => void;
  onTask: (name: string) => void;
  onCreateTime: () => void;
  onDirtyChange?: (dirty: boolean) => void;
  onDiscard?: () => void;
}) {
  const t = translator(state.settings.language);
  const request = useResource();
  const [kind, setKind] = useState<"event" | "time">(
    source?.trigger_type ?? "event",
  );
  const [name, setName] = useState(source?.name ?? "");
  const [url, setUrl] = useState("");
  const [targets, setTargets] = useState(source?.runtime_names ?? []);
  const [baseline, setBaseline] = useState({
    name: source?.name ?? "",
    targets: source?.runtime_names ?? [],
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const live = useRef(true);
  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
    };
  }, []);
  const save = async (event: FormEvent) => {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      let id = source?.source_id;
      if (!source) {
        const value = await request<ConnectorView>({
          type: "connector",
          action: "create",
          name,
          runtime_names: targets,
          binding: { url },
        });
        id = value.source_id;
      } else if (kind !== "time") {
        const patch: Extract<ConnectorRequest, { action: "update" }> = {
          type: "connector",
          action: "update",
          source_id: source.source_id,
        };
        if (name.trim() !== baseline.name) patch.name = name.trim();
        if (JSON.stringify(targets) !== JSON.stringify(baseline.targets))
          patch.runtime_names = targets;
        if (Object.keys(patch).length > 3) await request(patch);
      }
      if (id && live.current) {
        setBaseline({ name: name.trim(), targets });
        onDirtyChange?.(false);
        onSave(id);
      }
    } catch (reason) {
      if (live.current) setError(reason);
    } finally {
      if (live.current) setBusy(false);
    }
  };
  const remoteChanged =
    !source ||
    (kind !== "time" &&
      (name.trim() !== baseline.name ||
        JSON.stringify(targets) !== JSON.stringify(baseline.targets)));
  const dirty = source
    ? remoteChanged
    : Boolean(name.trim() || url || targets.length);
  useDesktopEditor("tasks", state.activePage === "tasks" && (dirty || busy), {
    dirty,
    saving: busy,
    leave: onDiscard,
  });
  const back = useMobileBack();
  useEditorBack(dirty || busy, dirty, busy, () => {
    onDiscard?.();
    back?.leave();
  });
  useEffect(() => {
    onDirtyChange?.(dirty);
  }, [dirty, onDirtyChange]);
  useEffect(() => () => onDirtyChange?.(false), [onDirtyChange]);
  const parsedSchedule = source?.schedule
    ? parseScheduleTime(source.schedule)
    : undefined;
  const scheduleLabel = parsedSchedule
    ? `${t(parsedSchedule.preset === "daily" ? "taskDaily" : "taskWeekdays")} ${parsedSchedule.time}`
    : source?.schedule === "0 * * * *"
      ? t("taskHourly")
      : t("taskCustomSchedule");
  return (
    <form className="flow-source-form" onSubmit={(event) => void save(event)}>
      {source?.available === false && (
        <p className="flow-hint">{t("flowUnavailableSource")}</p>
      )}
      {source && (
        <>
          <div className="flow-detail-meta">
            <span className="flow-type" data-time={kind === "time"}>
              {kind}
            </span>
          </div>
          <Facts
            values={[
              [
                t("flowNextAt"),
                source.next_trigger_at &&
                  formatDate(source.next_trigger_at, state.settings.language),
              ],
              [
                t("flowDelivery"),
                (source.pending_delivery_count ?? 0) > 0 &&
                  t("flowDelivering", {
                    count: source.pending_delivery_count!,
                  }),
              ],
            ]}
          />
        </>
      )}
      {source?.last_error && (
        <p className="action-error" role="alert">
          {source.last_error}
        </p>
      )}
      {!source && (
        <div
          className="flow-source-types"
          role="group"
          aria-label={t("flowSourceType")}
        >
          {(["event", "time"] as const).map((value) => (
            <button
              key={value}
              type="button"
              aria-pressed={kind === value}
              onClick={() => setKind(value)}
            >
              {t(value === "event" ? "flowEventType" : "flowTimeType")}
            </button>
          ))}
        </div>
      )}
      {kind === "time" ? (
        <>
          {!source && <p className="flow-hint">{t("flowTimeHint")}</p>}
          {source && (
            <>
              {source.schedule && (
                <div className="flow-time-plan">
                  <strong>{scheduleLabel}</strong>
                  <small>{state.clientInfo?.timezone}</small>
                </div>
              )}
              <button
                type="button"
                className="secondary"
                onClick={() => onTask(source.runtime_names[0])}
              >
                {t("flowEditTime")}
                <ArrowUpRight size={14} />
              </button>
            </>
          )}
          {!source && (
            <>
              {agents
                .filter(
                  (agent) =>
                    agent.agent_type !== "event" && agent.agent_type !== "chat",
                )
                .map((agent) => (
                  <button
                    className="flow-file"
                    key={agent.agent_name}
                    type="button"
                    onClick={() => onTask(agent.agent_name)}
                  >
                    <span>⏰ {runtimeLabel(agent.agent_name, t)}</span>
                    <ArrowUpRight size={14} />
                  </button>
                ))}
              <button type="button" className="primary" onClick={onCreateTime}>
                {t("flowCreateTime")}
              </button>
            </>
          )}
        </>
      ) : (
        <>
          {!source && <p className="flow-hint">{t("flowSourceHint")}</p>}
          <label>
            {t("flowSourceName")}
            <input
              value={name}
              maxLength={80}
              required
              onChange={(event) => setName(event.target.value)}
            />
          </label>
          {!source && (
            <label>
              {t("flowSourceUrl")}
              <input
                type="url"
                placeholder="https://example.com/events"
                value={url}
                required
                onChange={(event) => setUrl(event.target.value)}
              />
            </label>
          )}
          <fieldset>
            <legend>{t("flowSourceTargets")}</legend>
            {agents
              .filter((agent) => agent.agent_type === "event")
              .map((agent) => (
                <label className="flow-check" key={agent.agent_name}>
                  <input
                    type="checkbox"
                    checked={targets.includes(agent.agent_name)}
                    onChange={(event) =>
                      setTargets((value) =>
                        event.target.checked
                          ? [...value, agent.agent_name]
                          : value.filter((name) => name !== agent.agent_name),
                      )
                    }
                  />
                  {runtimeLabel(agent.agent_name, t)}
                </label>
              ))}
            {source && !targets.length && (
              <p className="flow-hint">{t("flowTargetHint")}</p>
            )}
          </fieldset>
        </>
      )}
      {(source || kind === "event") && (
        <>
          {source && (
            <TraceDetails
              label={t("originalInformation")}
              values={[
                [t("flowSourceId"), source.source_id],
                [t("flowSourceUrl"), source.binding?.url],
                [t("taskScheduleExpression"), source.schedule],
                [
                  t("flowCollectedAt"),
                  source.last_collected_at &&
                    formatDate(
                      source.last_collected_at,
                      state.settings.language,
                    ),
                ],
                [
                  t("flowAdmittedAt"),
                  source.last_admitted_at &&
                    formatDate(
                      source.last_admitted_at,
                      state.settings.language,
                    ),
                ],
              ]}
            />
          )}
          {error != null && (
            <p className="action-error" role="alert">
              {errorText(error, state.settings.language)}
            </p>
          )}
          {kind !== "time" && (
            <button
              className="primary"
              disabled={
                busy ||
                (Boolean(source) && !remoteChanged) ||
                (remoteChanged &&
                  (!state.proactive?.live || source?.available === false)) ||
                (!source && (!targets.length || !name.trim() || !url))
              }
            >
              {busy && <LoaderCircle size={14} className="flow-spin" />}
              {t(source ? "taskSave" : "flowAddSource")}
            </button>
          )}
          {dirty && (
            <button
              type="button"
              className="secondary"
              disabled={busy}
              onClick={onDiscard}
            >
              {t("backendDiscard")}
            </button>
          )}
        </>
      )}
    </form>
  );
}
