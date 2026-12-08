import { runtimeLabel } from "../tasks/runtime-label.ts";
import { useEffect } from "react";
import { Mic, Square } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import Chat, { type ChatProps, type ComposerProps } from "../chat/index.tsx";

export default function DesktopChat(props: ChatProps) {
  return <Chat {...props} Composer={DesktopComposer} />;
}

function DesktopComposer({
  state,
  home,
  isRemy,
  busy,
  agentName,
  input,
  capture,
  voiceAvailable,
  narrationLabel,
  narrationProgress,
  run,
  active,
  clearing,
  ready,
  submit,
  submitLabel,
  canSubmit,
  editor,
}: ComposerProps) {
  const t = translator(state.settings.language);
  const voice = state.speech.playback;
  const focusSession = isRemy ? state.sessionId : null;
  useEffect(() => {
    if (state.chatVisible && active && !clearing) input.current?.focus();
  }, [state.chatVisible, active, clearing, input, focusSession]);
  const placeholder = busy
    ? t("draftWhileBusy")
    : isRemy
      ? t("agentMessagePlaceholder", { name: runtimeLabel(agentName, t) })
      : t("taskQueryPlaceholder");
  const captureLabel =
    capture.phase === "starting"
      ? "speechOpeningMic"
      : capture.phase === "transcribing"
        ? "speechTranscribing"
        : capture.limited
          ? "speechRecordingLimit"
          : "speechRecording";
  return (
    <footer
      className={home ? "chat-composer welcome-composer" : "chat-composer"}
    >
      {capture.notice && (
        <div className="voice-notice" role="status">
          {t(capture.notice)}
        </div>
      )}
      {(capture.phase || voice) && (
        <div className="voice-status" role="status">
          <span>
            {capture.phase
              ? t(captureLabel, { seconds: capture.seconds })
              : narrationLabel}
          </span>
          {capture.phase === "recording" && (
            <meter
              min={0}
              max={1}
              value={capture.level}
              aria-label={t("speechListening")}
            />
          )}
          {narrationProgress && (
            <small>
              {t(
                voice?.phase === "loading" && voice.preparing
                  ? "speechPreparingProgress"
                  : "speechProgress",
                narrationProgress,
              )}
            </small>
          )}
          {voice?.phase === "error" && (
            <button
              type="button"
              className="subtle"
              onClick={() => void run({ type: "speech.retry" })}
            >
              {t("speechRetry")}
            </button>
          )}
          <button
            type="button"
            className="subtle"
            aria-label={t(capture.phase ? "cancelRecording" : "stopSpeech")}
            onClick={() =>
              capture.phase
                ? capture.cancel()
                : void run({ type: "speech.stop" })
            }
          >
            ×
          </button>
        </div>
      )}
      <form
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        {editor({ placeholder, rows: 2 })}
        <button
          type="button"
          className={
            capture.phase === "recording"
              ? "mic-button recording"
              : "mic-button"
          }
          aria-label={t(
            capture.phase === "recording" ? "finishRecording" : "holdToSpeak",
          )}
          aria-pressed={capture.phase === "recording"}
          title={t(state.speech.asr ? "voiceShortcut" : "speechAsrUnavailable")}
          disabled={
            !ready || !voiceAvailable || capture.phase === "transcribing"
          }
          onPointerDown={(event) => {
            if (event.button !== 0) return;
            event.preventDefault();
            event.currentTarget.setPointerCapture(event.pointerId);
            capture.start();
          }}
          onPointerUp={capture.finish}
          onPointerCancel={capture.cancel}
          onLostPointerCapture={capture.finish}
          onClick={(event) => {
            if (event.detail === 0) capture.toggle();
          }}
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
            aria-label={submitLabel}
            disabled={!canSubmit}
          >
            ↑
          </button>
        )}
      </form>
      <div className="composer-meta">
        <span className="composer-location">
          <span
            className={
              state.chatConnection === "connected"
                ? "connection-dot online"
                : "connection-dot"
            }
            aria-hidden
          />
          {t(
            state.chatConnection === "connected"
              ? "memoryLocation"
              : "waitingService",
          )}
        </span>
        <span className="keyboard-hint">
          {state.speech.asr && (
            <ShortcutHint template={t("voiceShortcutHint")} keys="Ctrl + R" />
          )}
          <ShortcutHint template={t("newlineHint")} keys="Shift + Enter" />
        </span>
      </div>
    </footer>
  );
}

function ShortcutHint({ template, keys }: { template: string; keys: string }) {
  const [before, after] = template.split("{shortcut}");
  return (
    <span>
      {before}
      <kbd>{keys}</kbd>
      {after}
    </span>
  );
}
