import {
  AudioLines,
  ChevronRight,
  LoaderCircle,
  Mic,
  Pause,
  RotateCcw,
  Square,
} from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import Chat, { type ChatProps, type ComposerProps } from "../chat/index.tsx";
import { useHoldToTalk } from "./hold-to-talk.ts";
import RecordingField from "./recording-field.tsx";

export default function MobileChat(props: ChatProps) {
  return (
    <Chat
      {...props}
      touch
      Composer={MobileComposer}
      Narration={MobileNarration}
    />
  );
}

function MobileComposer({
  state,
  home,
  isRemy,
  draft,
  currentDraft,
  input,
  capture,
  voiceAvailable,
  ready,
  busy,
  active,
  showConnectionNotice,
  connectHere,
  run,
  submit,
  submitLabel,
  canSubmit,
  editor,
}: ComposerProps) {
  const language = state.settings.language;
  const t = translator(language);
  const canReconnect = state.chatConnection === "reconnecting";
  const recordingField = capture.releaseAction && capture.phase;
  const enabled = active && ready && !capture.phase;
  const fieldEnabled = enabled && !draft;
  const hold = useHoldToTalk({
    enabled,
    fieldEnabled,
    scope: JSON.stringify([active, state.sessionId, state.settings.endpoint]),
    tap: (microphone) => {
      if (microphone) capture.toggle();
      else input.current?.focus();
    },
    start: () => capture.start(!currentDraft() && !busy ? "send" : "draft"),
    finish: capture.finish,
    cancel: capture.cancel,
  });
  const placeholder = busy
    ? t("draftWhileBusy")
    : ready && voiceAvailable
      ? t("mobileMessagePlaceholder")
      : home
        ? t("mobileWelcomePlaceholder")
        : t("message");
  const captureLabel =
    capture.phase === "starting"
      ? "speechOpeningMic"
      : capture.phase === "transcribing"
        ? "speechTranscribing"
        : capture.limited
          ? "speechRecordingLimit"
          : "speechTapRecording";
  return (
    <footer className="chat-composer" data-mobile-chat={isRemy || undefined}>
      {showConnectionNotice && (
        <div className="mobile-connection-notice" role="status">
          <span>
            {t(
              state.chatConnection === "connecting"
                ? "backendConnecting"
                : canReconnect
                  ? "serviceReconnecting"
                  : "serviceDisconnected",
            )}
          </span>
          {state.chatConnection !== "connecting" && (
            <button type="button" onClick={connectHere}>
              {t(canReconnect ? "retryConnection" : "openConnectionSettings")}{" "}
              <ChevronRight size={14} aria-hidden />
            </button>
          )}
        </div>
      )}
      {capture.notice && (
        <div className="voice-notice" role="status">
          {t(capture.notice)}
        </div>
      )}
      {!capture.releaseAction && capture.phase && (
        <div className="voice-status" role="status">
          <span>{t(captureLabel, { seconds: capture.seconds })}</span>
          {capture.phase === "recording" && (
            <meter
              min={0}
              max={1}
              value={capture.level}
              aria-label={t("speechListening")}
            />
          )}
          <button
            type="button"
            className="subtle"
            aria-label={t("cancelRecording")}
            onClick={capture.cancel}
          >
            ×
          </button>
        </div>
      )}
      <form
        {...hold.handlers}
        data-hold-to-talk={fieldEnabled || hold.held}
        data-recording={Boolean(recordingField)}
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        {recordingField && (
          <RecordingField
            phase={recordingField}
            canceling={hold.canceling}
            canSend={
              capture.releaseAction === "send" && ready && !busy && !draft
            }
            limited={capture.limited}
            seconds={capture.seconds}
            level={capture.level}
            language={language}
            onCancel={capture.cancel}
          />
        )}
        {editor({
          placeholder,
          rows: 1,
          readOnly: Boolean(recordingField),
          hint:
            fieldEnabled && voiceAvailable
              ? t("mobileComposerHint")
              : undefined,
        })}
        <button
          type="button"
          className={
            capture.phase === "recording"
              ? "mic-button recording"
              : "mic-button"
          }
          aria-label={t(
            capture.phase === "recording"
              ? "finishRecording"
              : "startRecording",
          )}
          aria-pressed={capture.phase === "recording"}
          title={t(
            state.speech.asr ? "startRecording" : "speechAsrUnavailable",
          )}
          disabled={!ready || capture.phase === "transcribing"}
          onClick={() => capture.toggle()}
        >
          <Mic size={18} aria-hidden />
        </button>
        {state.pending?.streaming ? (
          <button
            type="button"
            className="stop-button"
            aria-label={t("stopReply")}
            onClick={() => void run({ type: "chat.stop" })}
          >
            <Square size={14} fill="currentColor" aria-hidden />
          </button>
        ) : (
          <button
            type="submit"
            className="send-button"
            hidden={isRemy && !draft.trim()}
            aria-label={submitLabel}
            disabled={!canSubmit}
            onMouseDown={(event) => {
              if (document.activeElement === input.current)
                event.preventDefault();
            }}
          >
            ↑
          </button>
        )}
      </form>
    </footer>
  );
}

function MobileNarration({
  state,
  run,
  narrationLabel,
  narrationProgress,
}: Pick<
  ComposerProps,
  "state" | "run" | "narrationLabel" | "narrationProgress"
>) {
  const voice = state.speech.playback;
  if (!voice) return null;
  const t = translator(state.settings.language);
  const Icon =
    voice.phase === "loading"
      ? LoaderCircle
      : voice.phase === "error"
        ? Pause
        : AudioLines;
  return (
    <div className="mobile-narration">
      <div className="mobile-narration-status" role="status">
        <Icon
          size={16}
          className={voice.phase === "loading" ? "activity-spinner" : undefined}
          aria-hidden
        />
        <div>
          <span>{narrationLabel}</span>
          {narrationProgress && (
            <small>{t("speechProgress", narrationProgress)}</small>
          )}
        </div>
      </div>
      {voice.phase === "error" && (
        <button
          type="button"
          className="icon-button"
          aria-label={t("speechRetry")}
          onClick={() => void run({ type: "speech.retry" })}
        >
          <RotateCcw size={16} aria-hidden />
        </button>
      )}
      <button
        type="button"
        className="icon-button"
        aria-label={t("stopSpeech")}
        onClick={() => void run({ type: "speech.stop" })}
      >
        <Square size={13} fill="currentColor" aria-hidden />
      </button>
    </div>
  );
}
