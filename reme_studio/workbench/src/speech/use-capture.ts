import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { UiError } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import { useHost } from "../host.ts";
import { openRecorder } from "./recorder.ts";
import {
  CaptureSession,
  emptyCapture,
  type ReleaseAction,
} from "./capture-session.ts";

export function useCapture(
  state: StudioState,
  insert: (text: string, releaseAction?: ReleaseAction) => void,
  fail: (error: unknown) => void,
) {
  const host = useHost();
  const [capture, setCapture] = useState(emptyCapture);
  const latest = useRef({ state, insert, fail, host });
  latest.current = { state, insert, fail, host };
  const [session] = useState(
    () =>
      new CaptureSession({
        action: (action) => latest.current.host.action(action),
        transcribe: (request) => latest.current.host.transcribe(request),
        openRecorder: (signal, progress) =>
          (latest.current.host.openRecorder ?? openRecorder)(signal, progress),
        change: setCapture,
        insert: (text, releaseAction) =>
          latest.current.insert(text, releaseAction),
        fail: (error) => latest.current.fail(error),
      }),
  );
  const cancel = () => session.cancel();
  const start = (options: Parameters<CaptureSession["start"]>[0] = {}) => {
    if (!latest.current.state.chatVisible) return;
    if (!latest.current.state.speech.asr) {
      latest.current.fail(new UiError("speechAsrUnavailable"));
      return;
    }
    if (
      !latest.current.state.speech.ready ||
      latest.current.state.chatConnection !== "connected"
    ) {
      latest.current.fail(new UiError("speechNotReady"));
      return;
    }
    void session.start(options);
  };
  useEffect(() => {
    session.sync(state.speech.capture?.id);
  }, [state.speech.capture, session]);
  useLayoutEffect(() => {
    cancel();
    session.clearNotice();
  }, [state.sessionId, state.settings.endpoint]);
  useLayoutEffect(() => {
    if (!state.chatVisible || state.chatConnection !== "connected") cancel();
  }, [state.chatVisible, state.chatConnection]);
  useEffect(() => {
    if (!capture.notice) return;
    const timer = setTimeout(() => session.clearNotice(), 3000);
    return () => clearTimeout(timer);
  }, [capture.notice, session]);
  useLayoutEffect(
    () => () => {
      cancel();
    },
    [],
  );
  useEffect(() => {
    const key = (event: KeyboardEvent) => {
      if (!latest.current.state.chatVisible) return;
      const modifier =
        event.ctrlKey ||
        (document.documentElement.dataset.platform === "darwin" &&
          event.metaKey);
      if (
        modifier &&
        !event.shiftKey &&
        !event.altKey &&
        event.code === "KeyR"
      ) {
        event.preventDefault();
        if (!event.repeat)
          void start({
            held: true,
            heldModifier: event.metaKey ? "Meta" : "Control",
          });
        return;
      }
      if (event.repeat) return;
      if (event.key === "Escape" && session.state.phase) {
        event.preventDefault();
        cancel();
      } else if (
        (event.metaKey || event.ctrlKey) &&
        event.shiftKey &&
        event.code === "KeyM"
      ) {
        event.preventDefault();
        if (session.state.phase) void session.finish();
        else start();
      }
    };
    window.addEventListener("keydown", key);
    const release = (event: KeyboardEvent) => {
      if (session.releaseKey(event.code, event.key)) event.preventDefault();
    };
    window.addEventListener("keyup", release);
    const blur = () => {
      if (!latest.current.host.openRecorder || !session.preparing) cancel();
    };
    window.addEventListener("blur", blur);
    const back = (event: Event) => {
      if (event.defaultPrevented || !session.state.phase) return;
      event.preventDefault();
      cancel();
    };
    window.addEventListener("reme-mobile-back", back);
    return () => {
      window.removeEventListener("keydown", key);
      window.removeEventListener("keyup", release);
      window.removeEventListener("blur", blur);
      window.removeEventListener("reme-mobile-back", back);
    };
  }, []);
  return {
    ...capture,
    start: (releaseAction?: ReleaseAction) =>
      start({ held: true, releaseAction }),
    finish: () => void session.finish(),
    cancel,
    toggle: () => {
      if (session.state.phase) void session.finish();
      else start();
    },
  };
}
