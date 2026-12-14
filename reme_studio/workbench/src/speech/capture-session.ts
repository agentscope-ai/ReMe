import { randomUUID } from "../../../client/src/uuid.ts";
import { deserializeError, UiError } from "../../../client/src/i18n.ts";
import { MAX_RECORD_MS, MIN_RECORD_MS } from "../../../client/src/speech.ts";
import type { WorkbenchHost } from "../host.ts";
import type { openRecorder, Recorder } from "./recorder.ts";

export type ReleaseAction = "send" | "draft";

type Capture = {
  id: string;
  controller: AbortController;
  recorder?: Recorder;
  clip?: ReturnType<Recorder["stop"]>;
  phase: "starting" | "recording" | "transcribing";
  bound: boolean;
  held?: boolean;
  heldModifier?: "Meta" | "Control";
  releaseAction?: ReleaseAction;
  timer?: ReturnType<typeof setTimeout>;
};

export const emptyCapture = () => ({
  phase: null as Capture["phase"] | null,
  seconds: 0,
  level: 0,
  limited: false,
  notice: null as "speechNoInput" | "speechTooShort" | null,
  releaseAction: undefined as ReleaseAction | undefined,
});

/** One recording owns its permission request, audio, transcript and cleanup. */
export class CaptureSession {
  state = emptyCapture();
  private active: Capture | null = null;

  constructor(
    private readonly callbacks: Pick<WorkbenchHost, "action" | "transcribe"> & {
      openRecorder: typeof openRecorder;
      change: (state: ReturnType<typeof emptyCapture>) => void;
      insert: (text: string, releaseAction?: ReleaseAction) => void;
      fail: (error: unknown) => void;
    },
  ) {}

  private update(patch: Partial<typeof this.state>) {
    this.state = { ...this.state, ...patch };
    this.callbacks.change(this.state);
  }

  get preparing() {
    return this.active?.phase === "starting";
  }

  clearNotice() {
    if (this.state.notice) this.update({ notice: null });
  }

  cancel() {
    const capture = this.active;
    if (!capture) return;
    this.active = null;
    clearTimeout(capture.timer);
    capture.controller.abort();
    capture.recorder?.cancel();
    void this.callbacks
      .action({ type: "speech.cancel", id: capture.id })
      .catch(() => {});
    this.update({
      phase: null,
      level: 0,
      limited: false,
      releaseAction: undefined,
    });
  }

  sync(id: string | undefined) {
    const capture = this.active;
    if (!capture) return;
    if (id === capture.id) capture.bound = true;
    else if (capture.bound && capture.phase !== "transcribing") this.cancel();
  }

  private failed(capture: Capture, error: unknown) {
    if (this.active !== capture) return;
    if (
      !capture.controller.signal.aborted &&
      !(error instanceof UiError && error.key === "speechCancelled")
    )
      this.callbacks.fail(error);
    this.cancel();
  }

  private clip(capture: Capture) {
    return (capture.clip ??= Promise.resolve().then(() => {
      capture.controller.signal.throwIfAborted();
      return capture.recorder!.stop();
    }));
  }

  async finish() {
    const capture = this.active;
    if (!capture || capture.phase === "transcribing") return;
    if (capture.phase !== "recording" || !capture.recorder) {
      this.cancel();
      return;
    }
    capture.phase = "transcribing";
    clearTimeout(capture.timer);
    this.update({ phase: "transcribing" });
    try {
      const clip = await this.clip(capture);
      if (this.active !== capture) return;
      if (clip.duration < MIN_RECORD_MS) {
        this.update({ notice: "speechTooShort" });
        return;
      }
      if (!clip.audible) {
        this.update({ notice: "speechNoInput" });
        return;
      }
      const result = await this.callbacks.transcribe({
        id: capture.id,
        audio: clip.audio,
      });
      if (this.active !== capture) return;
      if (result.error) throw deserializeError(result.error);
      if (result.text.trim())
        this.callbacks.insert(result.text, capture.releaseAction);
      else this.update({ notice: "speechNoInput" });
    } catch (error) {
      this.failed(capture, error);
    } finally {
      if (this.active === capture) this.cancel();
    }
  }

  async start(
    options: Pick<Capture, "held" | "heldModifier" | "releaseAction"> = {},
  ) {
    if (this.active) return;
    this.callbacks.fail(null);
    const capture: Capture = {
      id: randomUUID(),
      controller: new AbortController(),
      phase: "starting",
      bound: false,
      ...options,
    };
    this.active = capture;
    this.update({
      ...emptyCapture(),
      phase: "starting",
      releaseAction: capture.releaseAction,
    });
    try {
      await this.callbacks.action({ type: "speech.capture", id: capture.id });
      if (this.active !== capture) return;
      const recorder = await this.callbacks.openRecorder(
        capture.controller.signal,
        (seconds, level) => {
          if (this.active === capture && !this.state.limited)
            this.update({ seconds: Math.floor(seconds), level });
        },
      );
      if (this.active !== capture) {
        recorder.cancel();
        return;
      }
      capture.recorder = recorder;
      await this.callbacks.action({ type: "speech.recording", id: capture.id });
      if (this.active !== capture) return;
      capture.phase = "recording";
      this.update({ phase: "recording" });
      capture.timer = setTimeout(() => {
        if (this.active !== capture || capture.phase !== "recording") return;
        if (capture.held || capture.releaseAction) {
          // Stop the microphone at the limit; only release may submit a held recording.
          this.update({ limited: true, level: 0 });
          void this.clip(capture).catch((error) => this.failed(capture, error));
        } else void this.finish();
      }, MAX_RECORD_MS);
    } catch (error) {
      this.failed(capture, error);
    }
  }

  releaseKey(code: string, key: string) {
    if (
      !this.active?.heldModifier ||
      (code !== "KeyR" && key !== this.active.heldModifier)
    )
      return false;
    void this.finish();
    return true;
  }
}
