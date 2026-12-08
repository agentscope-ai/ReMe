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
import {
  localRecipients,
  outputLabel,
  outputTargets,
  outputPatch,
} from "./outputs.ts";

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
  const [targets, setTargets] = useState(() => outputTargets(source));
  const [baseline, setBaseline] = useState({
    name: source?.name ?? "",
    targets: outputTargets(source),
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
          runtime_names: targets.cloudevents,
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
        const changed = outputPatch(targets, baseline.targets);
        if (Object.keys(changed).length) patch.outputs = changed;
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
  const hasChanges =
    !source ||
    (kind !== "time" &&
      (name.trim() !== baseline.name ||
        JSON.stringify(targets) !== JSON.stringify(baseline.targets)));
  const dirty = source
    ? hasChanges
    : Boolean(name.trim() || url || targets.cloudevents.length);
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
      {source?.last_error && source.outputs.length < 2 && (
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
                onClick={() => onTask(localRecipients(source)[0])}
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
              disabled={busy}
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
                disabled={busy}
                required
                onChange={(event) => setUrl(event.target.value)}
              />
            </label>
          )}
          {(
            source?.outputs ?? [
              {
                source: "cloudevents",
                kind: "event" as const,
                remote_client: null,
                runtime_names: [],
                last_error: null,
                pending_delivery_count: null,
                last_collected_at: null,
              },
            ]
          ).map((output) => (
            <fieldset
              className="flow-output"
              key={output.source}
              disabled={busy}
            >
              <legend>
                {source ? outputLabel(output, t) : t("flowSourceTargets")}
                {source &&
                  source.outputs.filter((item) => item.kind === output.kind)
                    .length > 1 &&
                  ` · ${output.source}`}
              </legend>
              {source && (
                <p className="flow-hint">
                  {output.remote_client === null
                    ? t("flowLocalOutput")
                    : t("flowRemoteOutput", { client: output.remote_client })}
                </p>
              )}
              <OutputRecipients
                targets={targets[output.source] ?? []}
                remote={output.remote_client !== null}
                agents={agents}
                t={t}
                onChange={(names) =>
                  setTargets((value) => ({ ...value, [output.source]: names }))
                }
              />
              {source && !targets[output.source]?.length && (
                <p className="flow-hint">{t("flowTargetHint")}</p>
              )}
              {source && (
                <Facts
                  values={[
                    [
                      t("flowCollectedAt"),
                      output.last_collected_at &&
                        formatDate(
                          output.last_collected_at,
                          state.settings.language,
                        ),
                    ],
                    [
                      t("flowDelivery"),
                      (output.pending_delivery_count ?? 0) > 0 &&
                        t("flowDelivering", {
                          count: output.pending_delivery_count!,
                        }),
                    ],
                  ]}
                />
              )}
              {output.last_error && source && source.outputs.length > 1 && (
                <p className="action-error" role="alert">
                  {output.last_error}
                </p>
              )}
              {source && (
                <TraceDetails
                  label={t("originalInformation")}
                  values={[["source", output.source]]}
                />
              )}
            </fieldset>
          ))}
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
                (Boolean(source) && !hasChanges) ||
                (hasChanges &&
                  (!state.proactive?.live || source?.available === false)) ||
                (!source &&
                  (!targets.cloudevents.length || !name.trim() || !url))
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

function OutputRecipients({
  targets,
  remote,
  agents,
  t,
  onChange,
}: {
  targets: string[];
  remote: boolean;
  agents: AgentView[];
  t: ReturnType<typeof translator>;
  onChange: (targets: string[]) => void;
}) {
  const [text, setText] = useState(() => targets.join(", "));
  if (remote)
    return (
      <label>
        {t("flowSourceTargets")}
        <input
          value={text}
          placeholder={t("flowRemoteTargets")}
          onChange={(event) => {
            setText(event.target.value);
            onChange(event.target.value.split(/[,\s]+/u).filter(Boolean));
          }}
        />
        <small>{t("flowRemoteTargets")}</small>
      </label>
    );
  const names = [
    ...new Set([
      ...agents
        .filter((agent) => agent.agent_type === "event")
        .map((agent) => agent.agent_name),
      ...targets,
    ]),
  ];
  return (
    <div role="group" aria-label={t("flowSourceTargets")}>
      {names.map((name) => (
        <label className="flow-check" key={name}>
          <input
            type="checkbox"
            checked={targets.includes(name)}
            onChange={(event) =>
              onChange(
                event.target.checked
                  ? [...targets, name]
                  : targets.filter((value) => value !== name),
              )
            }
          />
          {runtimeLabel(name, t)}
        </label>
      ))}
    </div>
  );
}
