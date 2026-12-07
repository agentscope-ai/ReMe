import {
  useEffect,
  useRef,
  useState,
  type ComponentType,
  type ReactNode,
} from "react";
import { ArrowUpRight, CheckCheck, RefreshCw } from "lucide-react";
import type { StudioState } from "../../client/src/protocol.ts";
import { errorText, translator } from "../../client/src/i18n.ts";
import { useHost } from "./host.ts";
import type { ChatProps } from "./chat/index.tsx";
import { remySections, type RemySection } from "./remy-sections.ts";
import AgentDocument from "./agent-document.tsx";
import AgentResources from "./agent-resources.tsx";
import Reminders from "./reminders.tsx";
import { useNavigationState } from "./navigation.tsx";

/** Remy's conversation, document and mailbox navigation. */
export default function RemyWorkspace({
  state,
  Chat,
  render,
  onNavigate,
  canClearContext,
  clearDialogOpen,
  onClearDialogChange,
}: RemyProps & {
  Chat: ComponentType<ChatProps>;
  render: (view: RemyView) => ReactNode;
}) {
  const { action } = useHost();
  const t = translator(state.settings.language);
  const active = state.activePage === "remy";
  const agent = state.agents?.find((item) => item.agent_name === "Remy");
  const [section, setSection] = useNavigationState<RemySection>(
    "remy",
    "section",
    "chat",
  );
  const [, selectReminder] = useNavigationState("remy", "reminder", "");
  const [, selectMail] = useNavigationState("remy", "Remy:inbox:selected", "");
  const [draft, setDraft] = useState("");
  const [error, setError] = useState<unknown>(null);
  const [inboxRevision, setInboxRevision] = useState(0);
  const [marking, setMarking] = useState(false);
  const focus = useRef(0);
  useEffect(() => {
    if (!active || section !== "chat") {
      onClearDialogChange(false);
    }
  }, [active, section, onClearDialogChange]);
  useEffect(() => {
    void action({
      type: "remy.conversation",
      visible: section === "chat",
    }).catch(setError);
  }, [action, section]);
  useEffect(() => {
    if (
      !active ||
      !state.focusRequest ||
      focus.current === state.focusRequest ||
      !state.focusTarget
    )
      return;
    focus.current = state.focusRequest;
    const target = state.focusTarget;
    if (target.kind === "mail") {
      if (target.agentName !== "Remy") return;
      selectMail(target.id);
      setSection("inbox");
    } else if (target.kind === "reminders") {
      setError(null);
      selectReminder(target.id);
      setSection("reminders");
    } else {
      setError(null);
      setSection("chat");
    }
  }, [
    active,
    state.focusRequest,
    state.focusTarget,
    selectMail,
    selectReminder,
    setSection,
  ]);
  const connected = state.connection === "connected";
  const canMarkAllRead = state.unread > 0 && !marking;
  const markAllRead = () => {
    if (!canMarkAllRead) return;
    setMarking(true);
    setError(null);
    void action({ type: "items.read" })
      .catch(setError)
      .finally(() => setMarking(false));
  };
  const navigate = (value: RemySection) => {
    setError(null);
    setSection(value);
    onNavigate?.();
  };
  const label = remySections.find(([id]) => id === section)![1];

  return render({
    section,
    title: section === "chat" ? "Remy" : t(label),
    navigate,
    actions: (
      <div className="remy-page-actions">
        {section === "reminders" && (
          <button
            type="button"
            className="titlebar-button"
            disabled={!canMarkAllRead}
            aria-label={t("markAllRead")}
            title={t("markAllRead")}
            onClick={markAllRead}
          >
            <CheckCheck size={16} aria-hidden />
            <span className="remy-action-label">{t("markAllRead")}</span>
          </button>
        )}
        {section === "document" && (
          <button
            type="button"
            className="titlebar-button"
            aria-label={t("openInKnowledge")}
            title={t("openInKnowledge")}
            disabled={!connected || !agent?.memory_path}
            onClick={() => {
              if (agent?.memory_path)
                void action({
                  type: "document.open",
                  path: agent.memory_path,
                }).catch(setError);
            }}
          >
            <ArrowUpRight size={17} aria-hidden />
          </button>
        )}
        {section === "inbox" && (
          <button
            type="button"
            className="titlebar-button"
            aria-label={t("refreshInbox")}
            title={t("refreshInbox")}
            disabled={!connected}
            onClick={() => setInboxRevision((value) => value + 1)}
          >
            <RefreshCw size={16} aria-hidden />
          </button>
        )}
      </div>
    ),
    content: (
      <section className="agent-workspace">
        {error != null && (
          <p className="action-error" role="alert">
            {errorText(error, state.settings.language)}
          </p>
        )}
        <div className="agent-content">
          {section === "chat" && (
            <div className="agent-chat">
              <Chat
                state={state}
                active={active}
                canClearContext={canClearContext}
                clearDialogOpen={clearDialogOpen}
                onClearDialogChange={onClearDialogChange}
                draft={draft}
                onDraft={setDraft}
              />
            </div>
          )}
          {section !== "chat" && (
            <section className="agent-resource-page" aria-label={t(label)}>
              {section === "document" &&
                (agent?.memory_path ? (
                  <AgentDocument
                    state={state}
                    agentName="Remy"
                    path={agent.memory_path}
                  />
                ) : (
                  <p className="document-loading">{t("documentLoading")}</p>
                ))}
              {section === "reminders" && <Reminders state={state} />}
              {section === "inbox" && (
                <AgentResources
                  state={state}
                  agentName="Remy"
                  inbox
                  revision={inboxRevision}
                  showRefresh={false}
                />
              )}
            </section>
          )}
        </div>
      </section>
    ),
  });
}
export type RemyProps = {
  state: StudioState;
  onNavigate?: () => void;
  canClearContext: boolean;
  clearDialogOpen: boolean;
  onClearDialogChange: (open: boolean) => void;
};
interface RemyView {
  section: RemySection;
  title: string;
  navigate: (section: RemySection) => void;
  actions: ReactNode;
  content: ReactNode;
}
