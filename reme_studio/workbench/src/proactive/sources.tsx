import { useState } from "react";
import { ArrowUpRight, FileText, Radio } from "lucide-react";
import type { StudioState } from "../../../client/src/protocol.ts";
import type { ConnectorView } from "../../../client/src/wire.ts";
import { translator, errorText } from "../../../client/src/i18n.ts";
import type { TaskLocation } from "../tasks/location.ts";
import { runtimeLabel } from "../tasks/runtime-label.ts";
import { useHost } from "../host.ts";
import { useDesktopNavigation } from "../desktop-navigation.tsx";
import { formatDate, useResource } from "../resources.ts";
import { Switch } from "../ui.tsx";
import { sourceIcon, sourceLabel } from "./flow.ts";
import { SourceStatus } from "./status.tsx";
import { localRecipients } from "./outputs.ts";
import SourceEditor from "./source-editor.tsx";
import "./sources.css";

export default function SourcePage({
  state,
  sourceId,
  onSelect,
  onSaved,
  onEditingChange,
  navigationBlocked,
}: {
  state: StudioState;
  sourceId?: string;
  onSelect: (location: TaskLocation) => void;
  onSaved: (id: string) => void;
  onEditingChange: (dirty: boolean) => void;
  navigationBlocked: boolean;
}) {
  const t = translator(state.settings.language);
  const request = useResource();
  const { action } = useHost();
  const desktopNavigate = useDesktopNavigation();
  const source = state.proactive?.overview?.sources.find(
    (item) => item.source_id === sourceId,
  );
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const [revision, setRevision] = useState(0);
  const [error, setError] = useState<unknown>(null);
  const toggle = async (value: ConnectorView) => {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      await request({
        type: "connector",
        action: "update",
        source_id: value.source_id,
        enabled: !value.enabled,
      });
    } catch (reason) {
      setError(reason);
    } finally {
      setBusy(false);
    }
  };
  const Icon = source ? sourceIcon(source) : Radio;
  const events =
    state.proactive?.overview?.event_inbox.items.filter((item) =>
      item.source_refs.some((ref) => ref.source_id === sourceId),
    ) ?? [];
  if (sourceId && !source)
    return (
      <p className="document-loading">
        {t(
          state.proactive?.overview
            ? "flowUnavailableSource"
            : "flowConnecting",
        )}
      </p>
    );
  return (
    <div className="source-page">
      <header className="source-page-heading">
        <span className="source-page-icon">
          <Icon size={24} strokeWidth={1.5} />
        </span>
        <div>
          <h1>
            {source
              ? sourceLabel(source, state.settings.language)
              : t("flowAddSource")}
          </h1>
          {source && (
            <div className="source-page-state">
              {source.trigger_type !== "time" && (
                <Switch
                  checked={source.enabled === true}
                  disabled={
                    busy || !state.proactive?.live || source.available !== true
                  }
                  aria-label={t("flowSourceEnabled")}
                  onCheckedChange={() => void toggle(source)}
                />
              )}
              <SourceStatus
                source={source}
                language={state.settings.language}
              />
            </div>
          )}
        </div>
      </header>
      {(error != null || navigationBlocked) && (
        <p className="action-error" role="alert">
          {navigationBlocked
            ? t("documentUnsaved")
            : errorText(error, state.settings.language)}
        </p>
      )}
      <div className="source-page-columns">
        <section className="source-settings">
          <h2>{t("settings")}</h2>
          <SourceEditor
            key={`${sourceId ?? "new"}:${revision}`}
            state={state}
            source={source}
            agents={state.proactive?.overview?.agents ?? state.agents ?? []}
            onDirtyChange={onEditingChange}
            onDiscard={() => {
              setRevision((value) => value + 1);
              onEditingChange(false);
              setSaved(false);
            }}
            onSave={(id) => {
              setSaved(true);
              onSaved(id);
            }}
            onTask={(agentName) => onSelect({ agentName, section: "manage" })}
            onCreateTime={() =>
              onSelect({ section: "create", trigger: "time" })
            }
          />
          {saved && (
            <p className="source-save-status" role="status">
              {t("taskSaved")}
            </p>
          )}
        </section>
        {source && (
          <aside className="source-context">
            <section>
              <h2>{t("flowConnectedRuntimes")}</h2>
              {localRecipients(source).length ? (
                localRecipients(source).map((name) => (
                  <button
                    type="button"
                    key={name}
                    className="source-context-link"
                    onClick={() =>
                      onSelect({ agentName: name, section: "chat" })
                    }
                  >
                    <span>{runtimeLabel(name, t)}</span>
                    <ArrowUpRight size={14} />
                  </button>
                ))
              ) : (
                <p>{t("flowNoConnections")}</p>
              )}
            </section>
            <section>
              <h2>{t("flowSourceRecent")}</h2>
              <p>{t("flowSourceRecentHint")}</p>
              {events.length ? (
                events.slice(0, 8).map((item) => (
                  <button
                    type="button"
                    className="source-event"
                    key={`${item.agent_name}:${item.id}`}
                    onClick={() =>
                      onSelect({ agentName: item.agent_name, section: "inbox" })
                    }
                  >
                    <small>
                      {formatDate(item.received_at, state.settings.language)} ·{" "}
                      {runtimeLabel(item.agent_name, t)}
                    </small>
                    <span>{item.event?.description || t("flowInputs")}</span>
                  </button>
                ))
              ) : (
                <p>{t("flowSourceNoEvents")}</p>
              )}
            </section>
            {events.some((item) => item.event?.paths?.length) && (
              <section>
                <h2>{t("originalInformation")}</h2>
                {[...new Set(events.flatMap((item) => item.event?.paths ?? []))]
                  .slice(0, 6)
                  .map((path) => (
                    <button
                      type="button"
                      className="source-context-link"
                      key={path}
                      onClick={() => {
                        const open = () =>
                          void action({ type: "document.open", path }).catch(
                            setError,
                          );
                        if (desktopNavigate) desktopNavigate(open);
                        else open();
                      }}
                    >
                      <FileText size={14} />
                      <span>{path.split("/").at(-1)}</span>
                      <ArrowUpRight size={13} />
                    </button>
                  ))}
              </section>
            )}
          </aside>
        )}
      </div>
    </div>
  );
}
