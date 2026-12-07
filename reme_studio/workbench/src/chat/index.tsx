import {
  Fragment,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ComponentType,
  type ReactNode,
  type RefObject,
} from "react";
import {
  deserializeError,
  errorText,
  translator,
  UiError,
} from "../../../client/src/i18n.ts";
import { useHost } from "../host.ts";
import { watchReadReceipt } from "../read-receipt.ts";
import MessageBody, {
  formatTaskResult,
  isCompletedTurn,
  splitReminderSource,
} from "../message-body.tsx";
import type {
  StudioState,
  StudioAction,
} from "../../../client/src/protocol.ts";
import { useBackLayer } from "../mobile/back-layers.tsx";
import { useCapture } from "../speech/use-capture.ts";
import { messageKey } from "../../../client/src/message-key.ts";
import { useChatScroll } from "./use-chat-scroll.ts";
import {
  BookOpenText,
  Check,
  ChevronRight,
  FileText,
  Headphones,
  List,
  LoaderCircle,
  RotateCcw,
  Sparkle,
  Square,
} from "lucide-react";
import { useNavigationState } from "../navigation.tsx";
import MessageTime, { useCalendarTime } from "../message-time.tsx";
import { dayCaption, messageDate, messageDay } from "../time.ts";

const speechIcons = {
  idle: Headphones,
  loading: LoaderCircle,
  playing: Square,
  error: RotateCcw,
};

export type ChatProps = {
  draft: string;
  onDraft: (value: string) => void;
  state: StudioState;
  active: boolean;
  canClearContext: boolean;
  clearDialogOpen: boolean;
  onClearDialogChange: (open: boolean) => void;
};
type EditorView = {
  placeholder: string;
  rows: number;
  readOnly?: boolean;
  hint?: string;
};
export interface ComposerProps {
  state: StudioState;
  active: boolean;
  clearing: boolean;
  home: boolean;
  isRemy: boolean;
  agentName: string;
  draft: string;
  currentDraft: () => string;
  input: RefObject<HTMLTextAreaElement | null>;
  busy: boolean;
  ready: boolean;
  capture: ReturnType<typeof useCapture>;
  voiceAvailable: boolean;
  narrationLabel: string | null;
  narrationProgress: { part: number; total: number } | null;
  showConnectionNotice: boolean;
  connectHere: () => void;
  submit: () => void;
  submitLabel: string;
  canSubmit: boolean;
  run: (action: StudioAction) => Promise<boolean>;
  editor: (options: EditorView) => ReactNode;
}
export default function Chat({
  state,
  active,
  draft,
  onDraft,
  canClearContext,
  clearDialogOpen,
  onClearDialogChange,
  Composer,
  Narration,
  touch = false,
}: ChatProps & {
  Composer: ComponentType<ComposerProps>;
  Narration?: ComponentType<
    Pick<
      ComposerProps,
      "state" | "narrationLabel" | "narrationProgress" | "run"
    >
  >;
  touch?: boolean;
}) {
  const { action } = useHost();
  const [, setSettingsSection] = useNavigationState<string | null>(
    "settings",
    "section",
    null,
  );
  const language = state.settings.language;
  const calendarTime = useCalendarTime(active);
  const t = translator(language);
  const isRemy = (state.selectedAgentName ?? "Remy") === "Remy";
  const composerId = useId();
  const clearDialog = useRef<HTMLDialogElement>(null);
  const [clearing, setClearing] = useState(false);
  const [commandHidden, setCommandHidden] = useState(false);
  const [commandIndex, setCommandIndex] = useState(0);
  const query = draft;
  const setQuery = (value: string | ((current: string) => string)) => {
    const next = typeof value === "function" ? value(queryRef.current) : value;
    queryRef.current = next;
    setCommandHidden(false);
    setCommandIndex(0);
    onDraft(next);
  };
  const agent = state.agents?.find(
    (item) => item.agent_name === state.selectedAgentName,
  );
  const agentName = agent?.agent_name ?? "Remy";
  const taskTurn = state.messages.find((message) => message.taskInput)?.turnId;
  const [error, setError] = useState<unknown>(null);
  const {
    history,
    content,
    following,
    jumpToLatest,
    stopFollowing,
    reveal,
    prepend,
  } = useChatScroll(state.sessionId, active);
  const [historyWindow, setHistoryWindow] = useState({
    sessionId: state.sessionId,
    start: Math.max(0, state.messages.length - 80),
  });
  const historyStart =
    historyWindow.sessionId === state.sessionId &&
    historyWindow.start < state.messages.length
      ? historyWindow.start
      : Math.max(0, state.messages.length - 80);
  const workspace = state.clientInfo?.workspace_dir;
  const historyMessages = useMemo(
    () =>
      state.messages.slice(historyStart).map((message) => ({
        message,
        source: splitReminderSource(message, workspace),
      })),
    [state.messages, historyStart, workspace],
  );
  const openLink = useCallback((url: string) => {
    void action({ type: "link.open", url }).catch(setError);
  }, []);
  const openFile = useCallback((path: string) => {
    void action({ type: "document.open", path }).catch(setError);
  }, []);
  const input = useRef<HTMLTextAreaElement | null>(null);
  const queryRef = useRef(query);
  queryRef.current = query;
  const streaming = Boolean(state.pending?.streaming);
  const busy = clearing || streaming || (isRemy && state.status === "active");
  const ready =
    state.chatConnection === "connected" &&
    !!state.clientInfo?.jobs.includes("ask_agent") &&
    (isRemy ||
      (Boolean(state.taskRunId && state.sessionId) &&
        state.status !== "not_loaded"));
  const capture = useCapture(
    { ...state, chatVisible: state.chatVisible && active },
    (text, releaseAction) => {
      const value = queryRef.current;
      const from = input.current?.selectionStart ?? value.length;
      const to = input.current?.selectionEnd ?? from;
      const composed = value.slice(0, from) + text + value.slice(to);
      setQuery(composed);
      const sendImmediately =
        (releaseAction
          ? releaseAction === "send" && !value
          : state.settings.voiceAutoSend) &&
        !busy &&
        ready;
      if (sendImmediately) void send(composed);
      if (sendImmediately && releaseAction) return;
      requestAnimationFrame(() => {
        input.current?.focus();
        input.current?.setSelectionRange(
          from + text.length,
          from + text.length,
        );
      });
    },
    setError,
  );
  const recordingField = capture.releaseAction && capture.phase;
  const voiceAvailable = state.speech.asr && state.speech.ready;
  const voice = state.speech.playback;
  const narrationLabel =
    voice &&
    t(
      voice.phase === "loading"
        ? "speechLoading"
        : voice.phase === "error"
          ? "speechPaused"
          : "speechPlaying",
    );
  const narrationProgress =
    voice && voice.total > 1
      ? {
          part:
            voice.phase === "loading"
              ? (voice.preparing ?? voice.part)
              : voice.part,
          total: voice.total,
        }
      : null;
  const displayedError =
    error ?? (state.speech.error ? deserializeError(state.speech.error) : null);
  const focusedMessage = useRef("");
  const sending = useRef(false);
  const messages = state.messages;
  const focusedId =
    state.focusTarget?.kind === "message" ? state.focusTarget.id : null;
  const readableReminders = state.messages.filter(
    (message) =>
      message.source === "proactive" &&
      message.completed &&
      message.content.trim(),
  );
  const proactiveSignature = readableReminders
    .map((message) => JSON.stringify([message.id, message.originSessionId]))
    .join("\n");
  const readIds = useRef(new Set<string>());
  readIds.current = new Set(state.readMessageIds);
  const clearDisabled = clearing || !canClearContext;
  const commands = isRemy
    ? [
        {
          name: "/clear",
          label: t("clearContext"),
          run: () => onClearDialogChange(true),
        },
      ]
    : [];
  const commandQuery = query.trim().toLowerCase();
  const matchingCommands =
    active && !commandHidden && commandQuery.startsWith("/")
      ? commands.filter(({ name }) => name.startsWith(commandQuery))
      : [];
  useBackLayer(matchingCommands.length > 0, "input", () =>
    setCommandHidden(true),
  );
  const selectedCommand = matchingCommands[commandIndex];
  const submitCommand =
    selectedCommand ?? commands.find(({ name }) => name === commandQuery);
  const commandId = (name: string) => `${composerId}-command-${name.slice(1)}`;
  const run = async (value: Parameters<typeof action>[0]) => {
    setError(null);
    try {
      await action(value);
      return true;
    } catch (error) {
      setError(error);
      return false;
    }
  };

  useEffect(() => {
    if (!active || !state.chatVisible || !focusedId) return;
    const request = `${state.sessionId}:${state.focusRequest}:${focusedId}`;
    if (focusedMessage.current === request) return;
    const index = messages.findIndex((message) => message.id === focusedId);
    if (index >= 0 && index < historyStart) {
      stopFollowing();
      setHistoryWindow({
        sessionId: state.sessionId,
        start: Math.max(0, index - 10),
      });
      return;
    }
    const element = [
      ...(history.current?.querySelectorAll<HTMLElement>("[data-message-id]") ??
        []),
    ].find((node) => node.dataset.messageId === focusedId);
    if (element) {
      reveal(element);
      focusedMessage.current = request;
    }
  }, [
    focusedId,
    historyStart,
    state.focusRequest,
    state.chatVisible,
    state.messages,
    active,
    reveal,
    stopFollowing,
  ]);
  useLayoutEffect(() => {
    setHistoryWindow({
      sessionId: state.sessionId,
      start: Math.max(0, state.messages.length - 80),
    });
  }, [state.sessionId]);
  useLayoutEffect(() => {
    if (!state.pending?.streaming) return;
    jumpToLatest();
  }, [state.pending?.id, jumpToLatest]);
  useEffect(() => {
    if (following && state.messages.length - historyStart > 120)
      setHistoryWindow({
        sessionId: state.sessionId,
        start: state.messages.length - 80,
      });
  }, [state.messages.length, state.sessionId, historyStart, following]);
  useBackLayer(Boolean(clearDialogOpen), "overlay", () =>
    clearDialog.current?.close(),
  );
  useEffect(() => {
    const dialog = clearDialog.current;
    if (!dialog || dialog.open === clearDialogOpen) return;
    if (clearDialogOpen) dialog.showModal();
    else dialog.close();
  }, [active, isRemy, clearDialogOpen]);

  useEffect(() => {
    const root = history.current;
    if (
      !active ||
      !root ||
      !state.sessionId ||
      !state.chatVisible ||
      !state.chatFocused
    )
      return;
    const sessions = new Map(
      readableReminders.map((message) => [
        message.id,
        message.originSessionId ?? state.sessionId!,
      ]),
    );
    const visible = new Set<string>();
    const receipt = watchReadReceipt(async () => {
      const ids = [...visible].filter((id) => !readIds.current.has(id));
      if (!ids.length) return false;
      const bySession = new Map<string, string[]>();
      for (const id of ids) {
        const sessionId = sessions.get(id)!;
        const batch = bySession.get(sessionId);
        if (batch) batch.push(id);
        else bySession.set(sessionId, [id]);
      }
      await Promise.all(
        [...bySession].map(([sessionId, ids]) =>
          action({ type: "messages.read", sessionId, ids }),
        ),
      );
      return true;
    });
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const id = (entry.target as HTMLElement).dataset.readAnchor!;
          if (entry.isIntersecting) visible.add(id);
          else visible.delete(id);
        }
        receipt.schedule();
      },
      { root, threshold: 0.3 },
    );
    root
      .querySelectorAll<HTMLElement>("[data-read-anchor]")
      .forEach((element) => {
        if (sessions.has(element.dataset.readAnchor!))
          observer.observe(element);
      });
    return () => {
      receipt.close();
      observer.disconnect();
    };
  }, [
    state.sessionId,
    proactiveSignature,
    state.chatVisible,
    state.chatFocused,
    active,
    historyStart,
  ]);

  const send = async (text = queryRef.current) => {
    const value = text.trim();
    if (!value || busy || !ready || sending.current) return;
    sending.current = true;
    setQuery("");
    jumpToLatest();
    if (!(await run({ type: "chat.send", query: value })))
      setQuery((current) => current || value);
    sending.current = false;
  };

  const chooseCommand = (command: (typeof commands)[number]) => {
    if (!active) return;
    setCommandHidden(true);
    command.run();
  };
  const submit = () => {
    if (recordingField) return;
    if (submitCommand) chooseCommand(submitCommand);
    else void send();
  };
  const clearContext = async () => {
    if (!active || !isRemy || clearDisabled || sending.current) return;
    clearDialog.current?.close();
    const value = queryRef.current;
    sending.current = true;
    setClearing(true);
    setQuery("");
    if (
      !(await run({
        type: "session.new",
        expectedSessionId: state.unreadableSessionId,
      })) &&
      !queryRef.current
    ) {
      setQuery(value);
      setCommandHidden(true);
    }
    sending.current = false;
    setClearing(false);
  };

  const home = isRemy && messages.length === 0;
  const mobileHome = touch && home;
  const canReconnect = state.chatConnection === "reconnecting";
  const connectHere = () => {
    if (canReconnect) return void run({ type: "connection.retry" });
    setSettingsSection("connectionSettings");
    void run({ type: "page.select", page: "settings" });
  };
  const showConnectionNotice =
    mobileHome &&
    state.chatConnection !== "connected" &&
    !state.unreadableSessionId;
  return (
    <main className="conversation-pane" data-home={home}>
      {(state.chatError || state.connectionError) && !showConnectionNotice && (
        <div className="connection-banner" role="status">
          <span>{state.chatError || state.connectionError}</span>
          {isRemy && state.unreadableSessionId ? (
            <button
              disabled={clearDisabled}
              onClick={() => void clearContext()}
            >
              {t("startNewSession")}
            </button>
          ) : (
            <button onClick={connectHere}>
              {t(canReconnect ? "retryConnection" : "openConnectionSettings")}
            </button>
          )}
        </div>
      )}
      {displayedError !== null && (
        <div className="action-error" role="alert">
          <span>{errorText(displayedError, language)}</span>
          {touch &&
            displayedError instanceof UiError &&
            displayedError.key === "speechAsrUnavailable" && (
              <button
                onClick={() => {
                  setError(null);
                  setSettingsSection("speechSettings");
                  void run({ type: "page.select", page: "settings" });
                }}
              >
                {t("speechSettings")}
              </button>
            )}
          <button
            aria-label={t("closeNotice")}
            onClick={() => {
              setError(null);
              void action({ type: "speech.clearError" });
            }}
          >
            ×
          </button>
        </div>
      )}
      {Narration && voice && (
        <Narration
          state={state}
          run={run}
          narrationLabel={narrationLabel}
          narrationProgress={narrationProgress}
        />
      )}
      {home && (
        <div className="empty-chat">
          <h2>{t("welcomeTitle")}</h2>
          {!touch && (
            <>
              <p>{t("welcomeHint")}</p>
              {state.chatConnection !== "connected" &&
                !state.unreadableSessionId && (
                  <p className="start-hint">
                    {t("startService")}
                    <code>reme start config=proactive</code>
                  </p>
                )}
            </>
          )}
        </div>
      )}
      {!isRemy && state.chatConnection === "connected" && (
        <>
          {(state.taskRunStatus || state.newerTaskRun) && (
            <div className="task-conversation-status">
              {state.taskRunStatus && (
                <span
                  className={`message-status ${state.taskRunStatus.tone}`}
                  role="status"
                >
                  {state.taskRunStatus.tone === "working" && (
                    <LoaderCircle
                      size={15}
                      className="activity-spinner"
                      aria-hidden
                    />
                  )}
                  {state.taskRunStatus.text}
                </span>
              )}
              {state.newerTaskRun && (
                <button
                  type="button"
                  disabled={streaming}
                  onClick={() => void run({ type: "task.session.latest" })}
                >
                  {t("viewLatestTaskRun")}
                </button>
              )}
            </div>
          )}
          {!state.taskRunId && (
            <p className="document-loading" role="status">
              {t("waitingForFirstTaskRun")}
            </p>
          )}
          {state.status === "not_loaded" && (
            <p className="document-loading" role="status">
              {t("historyUnavailable")}
            </p>
          )}
        </>
      )}
      <div
        hidden={home}
        ref={history}
        className="chat-history"
        aria-label={t("history")}
      >
        <div ref={content} className="chat-content">
          {historyStart > 0 && (
            <button
              type="button"
              className="load-earlier"
              onClick={() => {
                prepend(() =>
                  setHistoryWindow({
                    sessionId: state.sessionId,
                    start: Math.max(0, historyStart - 80),
                  }),
                );
              }}
            >
              {t("loadEarlierMessages")}
            </button>
          )}
          {historyMessages.map(({ message, source }, index) => {
            const date = messageDate(message.createdAt);
            const day = messageDay(message.createdAt);
            const showDay =
              date &&
              day !== messageDay(historyMessages[index - 1]?.message.createdAt);
            const proactive = message.source === "proactive";
            const reminder = proactive && message.role === "assistant";
            const completed = isCompletedTurn(message);
            const result =
              agent?.agent_type === "event" &&
              taskTurn &&
              message.turnId === taskTurn
                ? formatTaskResult(message, language)
                : undefined;
            const canAct =
              message.role === "assistant" &&
              message.completed &&
              Boolean(message.content.trim()) &&
              !result &&
              !message.error &&
              message.status?.tone !== "error";
            const playback = voice?.messageId === message.id ? voice : null;
            const loadingSpeech = playback?.phase === "loading";
            const SpeechIcon =
              touch && loadingSpeech
                ? Square
                : speechIcons[playback?.phase ?? "idle"];
            const speakLabel = playback
              ? playback.phase === "error"
                ? "speechRetry"
                : "stopSpeech"
              : "readAloud";
            const speechHint = t(
              state.speech.tts ? speakLabel : "speechTtsUnavailable",
            );
            const body = (
              <MessageBody
                message={source?.display ?? result ?? message}
                language={language}
                showCompletion={false}
                onLink={openLink}
                workspace={workspace}
                onOpenFile={openFile}
              />
            );
            return (
              <Fragment key={messageKey(message)}>
                {showDay && (
                  <div className="conversation-day">
                    <time dateTime={day!}>
                      {dayCaption(date, language, calendarTime)}
                    </time>
                  </div>
                )}
                <article
                  data-message-id={message.id}
                  data-proactive={proactive}
                  data-task-input={message.taskInput}
                  className={`message ${message.role} ${focusedId === message.id ? "message-focused" : ""}`}
                >
                  {proactive && (
                    <span
                      className="message-read-anchor"
                      data-read-anchor={message.id}
                      aria-hidden
                    />
                  )}
                  {proactive && message.role === "user" && (
                    <div className="proactive-label">
                      <Sparkle size={15} aria-hidden />
                      {t("automaticTurn")}
                    </div>
                  )}
                  {message.taskInput ? (
                    <details className="task-input">
                      <summary>
                        <List size={15} aria-hidden />
                        <span>{t("taskInput")}</span>
                        <ChevronRight
                          size={13}
                          className="activity-chevron"
                          aria-hidden
                        />
                      </summary>
                      {body}
                    </details>
                  ) : (
                    body
                  )}
                  <footer className="message-footer">
                    <div className="message-metadata">
                      <MessageTime
                        value={message.createdAt}
                        language={language}
                      />
                      {(reminder || completed) && (
                        <span
                          className="message-footer-status"
                          title={reminder ? t("proactiveLabel") : undefined}
                        >
                          {reminder ? (
                            <Sparkle size={15} aria-hidden />
                          ) : (
                            <Check size={15} aria-hidden />
                          )}
                          {t(reminder ? "proactiveStatus" : "completed")}
                        </span>
                      )}
                    </div>
                    {source && (
                      <a
                        className="message-source-link"
                        href={`#reme-file=${encodeURIComponent(source.path)}`}
                        aria-label={t("openReminderSource", {
                          path: source.path,
                        })}
                        title={t("openReminderSource", { path: source.path })}
                        onClick={(event) => {
                          event.preventDefault();
                          openLink(event.currentTarget.hash);
                        }}
                      >
                        <FileText size={14} aria-hidden />
                      </a>
                    )}
                    {canAct && (
                      <div className="message-actions">
                        <button
                          type="button"
                          disabled={
                            !state.speech.tts || !state.speech.ready || !ready
                          }
                          aria-label={t(speakLabel)}
                          data-tooltip={speechHint}
                          aria-pressed={Boolean(playback)}
                          onClick={() =>
                            void run(
                              playback
                                ? {
                                    type:
                                      playback.phase === "error"
                                        ? "speech.retry"
                                        : "speech.stop",
                                  }
                                : {
                                    type: "speech.speak",
                                    sessionId: state.sessionId!,
                                    messageId: message.id,
                                  },
                            )
                          }
                        >
                          <SpeechIcon
                            size={15}
                            aria-hidden
                            className={
                              !touch && loadingSpeech
                                ? "activity-spinner"
                                : undefined
                            }
                          />
                        </button>
                        {reminder && (
                          <button
                            type="button"
                            aria-label={t("explainReminder")}
                            data-tooltip={t("explainReminder")}
                            disabled={busy || !ready}
                            onClick={() =>
                              void run({
                                type: "item.action",
                                action: "explain",
                                target: { kind: "message", id: message.id },
                              })
                            }
                          >
                            <BookOpenText size={15} aria-hidden />
                          </button>
                        )}
                      </div>
                    )}
                  </footer>
                </article>
              </Fragment>
            );
          })}
        </div>
        {!following && messages.length > 0 && (
          <button
            type="button"
            className="jump-to-latest"
            onClick={() => jumpToLatest(touch ? "smooth" : "instant")}
          >
            {t("jumpToLatest")}
          </button>
        )}
      </div>
      {active && isRemy && (
        <dialog
          ref={clearDialog}
          className="workspace-dialog"
          aria-labelledby={`${composerId}-clear-title`}
          aria-describedby={`${composerId}-clear-description`}
          onClose={() => onClearDialogChange(false)}
        >
          <h2 id={`${composerId}-clear-title`}>{t("clearContextTitle")}</h2>
          <p id={`${composerId}-clear-description`}>
            {t("clearConversationHint")}
          </p>
          {clearDisabled && <p role="status">{t("sessionBusy")}</p>}
          <footer>
            <button
              type="button"
              className="secondary"
              onClick={() => clearDialog.current?.close()}
            >
              {t("cancel")}
            </button>
            <button
              type="button"
              className="primary"
              disabled={clearDisabled}
              onClick={() => void clearContext()}
            >
              {t("newConversation")}
            </button>
          </footer>
        </dialog>
      )}
      <Composer
        state={state}
        active={active}
        clearing={clearing}
        home={home}
        isRemy={isRemy}
        agentName={agentName}
        draft={query}
        currentDraft={() => queryRef.current}
        input={input}
        busy={busy}
        ready={ready}
        capture={capture}
        voiceAvailable={voiceAvailable}
        narrationLabel={narrationLabel}
        narrationProgress={narrationProgress}
        showConnectionNotice={showConnectionNotice}
        connectHere={connectHere}
        submit={submit}
        submitLabel={submitCommand?.label ?? t("sendMessage")}
        canSubmit={Boolean(submitCommand || (!busy && ready && query.trim()))}
        run={run}
        editor={({ placeholder, rows, readOnly, hint }) => (
          <>
            {" "}
            {matchingCommands.length > 0 && (
              <div
                className="chat-command-menu"
                id={`${composerId}-commands`}
                role="listbox"
                aria-label={t("chatActions")}
              >
                {matchingCommands.map((command) => (
                  <button
                    key={command.name}
                    type="button"
                    id={commandId(command.name)}
                    role="option"
                    aria-selected={command === selectedCommand}
                    tabIndex={-1}
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={() => chooseCommand(command)}
                  >
                    <strong>{command.name}</strong>
                    <span>{command.label}</span>
                    {command === selectedCommand && <kbd aria-hidden>↵</kbd>}
                  </button>
                ))}
              </div>
            )}
            <textarea
              ref={input}
              value={query}
              readOnly={readOnly}
              onChange={(event) => setQuery(event.target.value)}
              onPointerDown={() => {
                void action({ type: "interaction" });
              }}
              placeholder={placeholder}
              aria-label={t("message")}
              aria-description={hint}
              aria-controls={selectedCommand && `${composerId}-commands`}
              aria-activedescendant={
                selectedCommand && commandId(selectedCommand.name)
              }
              aria-autocomplete={isRemy ? "list" : undefined}
              rows={rows}
              maxLength={100000}
              onKeyDown={(event) => {
                void action({ type: "interaction" });
                if (
                  event.nativeEvent.isComposing ||
                  event.nativeEvent.keyCode === 229
                )
                  return;
                if (selectedCommand && event.key === "Escape") {
                  event.preventDefault();
                  setCommandHidden(true);
                  return;
                }
                if (selectedCommand && event.key === "Tab" && !event.shiftKey) {
                  event.preventDefault();
                  setQuery(selectedCommand.name);
                  setCommandHidden(true);
                  return;
                }
                if (
                  selectedCommand &&
                  (event.key === "ArrowDown" || event.key === "ArrowUp")
                ) {
                  event.preventDefault();
                  const count = matchingCommands.length;
                  const direction = event.key === "ArrowDown" ? 1 : -1;
                  setCommandIndex(
                    (current) => (current + direction + count) % count,
                  );
                  return;
                }
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  submit();
                }
              }}
            />
          </>
        )}
      />
    </main>
  );
}
