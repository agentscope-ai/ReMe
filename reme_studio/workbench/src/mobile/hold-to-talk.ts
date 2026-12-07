import { useEffect, useRef, useState, type PointerEvent } from "react";

type Phase = "idle" | "pending" | "holding" | "canceling";
type Callbacks = {
  tap: () => void;
  start: () => void;
  finish: () => void;
  cancel: () => void;
  change: (phase: Phase) => void;
};
type PointerPosition = Pick<PointerEvent, "pointerId" | "clientX" | "clientY">;
type PointerOwner = {
  id: number;
  target: Pick<
    HTMLElement,
    "setPointerCapture" | "hasPointerCapture" | "releasePointerCapture"
  >;
};
type Press = PointerPosition & {
  button: number;
  isPrimary: boolean;
  currentTarget: PointerOwner["target"];
  preventDefault: () => void;
};

/** A short tap edits text; only a stationary long press owns a recording. */
export class HoldToTalk {
  private phase: Phase = "idle";
  private timer?: ReturnType<typeof setTimeout>;
  private pointer?: PointerOwner;
  private x = 0;
  private y = 0;

  constructor(private readonly callbacks: Callbacks) {}

  private change(phase: Phase) {
    if (this.phase === phase) return;
    this.phase = phase;
    this.callbacks.change(phase);
  }

  press(event: Press) {
    if (this.pointer || !event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    this.pointer = { id: event.pointerId, target: event.currentTarget };
    this.x = event.clientX;
    this.y = event.clientY;
    this.change("pending");
    this.timer = setTimeout(() => {
      this.change("holding");
      this.callbacks.start();
    }, 360);
  }

  move(event: PointerPosition) {
    if (event.pointerId !== this.pointer?.id) return;
    if (this.phase === "pending") {
      if (Math.hypot(event.clientX - this.x, event.clientY - this.y) > 12)
        this.cancel();
    } else if (this.phase !== "idle") {
      this.change(this.y - event.clientY >= 64 ? "canceling" : "holding");
    }
  }

  release(event: PointerPosition) {
    if (event.pointerId !== this.pointer?.id) return;
    this.move(event);
    const phase = this.phase;
    this.releasePointer();
    clearTimeout(this.timer);
    this.change("idle");
    if (phase === "pending") this.callbacks.tap();
    else if (phase === "holding") this.callbacks.finish();
    else if (phase === "canceling") this.callbacks.cancel();
  }

  tapIfPending(event: PointerPosition) {
    // WebKit can deliver a focus-producing click without a preceding pointerup.
    if (this.phase === "pending") this.release(event);
  }

  interrupt(event: Pick<PointerPosition, "pointerId">) {
    if (event.pointerId === this.pointer?.id) this.cancel();
  }

  cancel() {
    const recording = this.phase === "holding" || this.phase === "canceling";
    this.releasePointer();
    clearTimeout(this.timer);
    this.change("idle");
    if (recording) this.callbacks.cancel();
  }

  private releasePointer() {
    const pointer = this.pointer;
    this.pointer = undefined;
    if (pointer?.target.hasPointerCapture(pointer.id))
      pointer.target.releasePointerCapture(pointer.id);
  }
}

export function useHoldToTalk({
  enabled,
  fieldEnabled,
  scope,
  tap,
  start,
  finish,
  cancel,
}: {
  enabled: boolean;
  fieldEnabled: boolean;
  scope: string;
  tap: (microphone: boolean) => void;
  start: () => void;
  finish: () => void;
  cancel: () => void;
}) {
  const latest = useRef({ tap, start, finish, cancel });
  latest.current = { tap, start, finish, cancel };
  const pressedMic = useRef<HTMLButtonElement | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [gesture] = useState(
    () =>
      new HoldToTalk({
        tap: () => latest.current.tap(pressedMic.current !== null),
        start: () => latest.current.start(),
        finish: () => latest.current.finish(),
        cancel: () => latest.current.cancel(),
        change: setPhase,
      }),
  );
  useEffect(() => () => gesture.cancel(), [gesture, scope]);
  useEffect(() => {
    if (!enabled && phase === "pending") gesture.cancel();
  }, [enabled, phase, gesture]);
  useEffect(() => {
    const hide = () => {
      if (document.hidden) gesture.cancel();
    };
    document.addEventListener("visibilitychange", hide);
    return () => document.removeEventListener("visibilitychange", hide);
  }, [gesture]);
  return {
    held: phase === "holding" || phase === "canceling",
    canceling: phase === "canceling",
    handlers: {
      onPointerDown(event: PointerEvent<HTMLFormElement>) {
        if (!event.isPrimary || event.button !== 0) return;
        const control =
          event.target instanceof Element
            ? event.target.closest("button, a, input, select")
            : null;
        pressedMic.current =
          enabled &&
          control instanceof HTMLButtonElement &&
          control.matches(".mic-button:enabled")
            ? control
            : null;
        if (!enabled || (!pressedMic.current && (control || !fieldEnabled)))
          return;
        gesture.press(event);
      },
      onClickCapture(event: React.MouseEvent<HTMLFormElement>) {
        if (event.nativeEvent instanceof window.PointerEvent)
          gesture.tapIfPending(event.nativeEvent);
        // A touch on the mic has already resolved to a tap or a held recording.
        if (
          (event.detail > 0 ||
            (event.nativeEvent instanceof window.PointerEvent &&
              Boolean(event.nativeEvent.pointerType))) &&
          event.target instanceof Node &&
          pressedMic.current?.contains(event.target)
        ) {
          pressedMic.current = null;
          event.preventDefault();
          event.stopPropagation();
        }
      },
      onPointerMove(event: PointerEvent<HTMLFormElement>) {
        gesture.move(event);
      },
      onPointerUp(event: PointerEvent<HTMLFormElement>) {
        gesture.release(event);
      },
      onPointerCancel: (event: PointerEvent<HTMLFormElement>) =>
        gesture.interrupt(event),
      onLostPointerCapture(event: PointerEvent<HTMLFormElement>) {
        if (event.target === event.currentTarget) gesture.interrupt(event);
      },
      onContextMenu(event: React.MouseEvent<HTMLFormElement>) {
        if (
          phase !== "idle" ||
          (enabled &&
            (fieldEnabled ||
              (event.target instanceof Element &&
                event.target.closest(".mic-button"))))
        )
          event.preventDefault();
      },
    },
  };
}
