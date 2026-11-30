import assert from "node:assert/strict";
import test, { before, after, beforeEach } from "node:test";
import { UiError } from "../../client/src/i18n.ts";
import { validRecording } from "../../client/src/speech.ts";
import type { Recorder } from "../../workbench/src/speech/recorder.ts";

type Reply = {
  success: boolean;
  cancelled?: boolean;
  denied?: boolean;
  audio?: string;
  seconds?: number;
  level?: number;
};
let openRecorder: (
  signal: AbortSignal,
  progress: (seconds: number, level: number) => void,
) => Promise<Recorder>;
let startReply: Reply | null = null;
let pendingStart: number | undefined;
let pendingProgress: number | undefined;
let delayProgress = false;
const requests: string[] = [];
const pcm = Buffer.from(new Int16Array(16000).fill(2000).buffer).toString(
  "base64",
);
const bridge = {
  onmessage: null as ((event: { data: string }) => void) | null,
  postMessage(json: string) {
    const { action, id } = JSON.parse(json);
    requests.push(action);
    if (action === "recording.start") {
      if (startReply) reply(id, startReply);
      else pendingStart = id;
    } else if (action === "recording.cancel") {
      if (pendingStart !== undefined) {
        reply(pendingStart, { success: false, cancelled: true });
        pendingStart = undefined;
      }
      reply(id, { success: true });
    } else if (action === "recording.stop")
      reply(id, { success: true, audio: pcm });
    else if (action === "recording.progress") {
      if (delayProgress) pendingProgress = id;
      else reply(id, { success: true, seconds: 1, level: 0.5 });
    } else throw new Error(`Unexpected native request: ${action}`);
  },
};
const reply = (id: number, value: Reply) =>
  bridge.onmessage?.({ data: JSON.stringify({ id, ...value }) });
const savedWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
const savedDocument = Object.getOwnPropertyDescriptor(globalThis, "document");
before(async () => {
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: { RemeAndroid: bridge },
  });
  Object.defineProperty(globalThis, "document", {
    configurable: true,
    value: { documentElement: { dataset: {}, style: { setProperty() {} } } },
  });
  const module = await import("../src/native-bridge.ts");
  assert.ok(module.openNativeRecorder);
  openRecorder = module.openNativeRecorder;
});
beforeEach(() => {
  requests.length = 0;
  startReply = { success: true };
  delayProgress = false;
  pendingStart = undefined;
  pendingProgress = undefined;
});
after(() => {
  if (savedWindow) Object.defineProperty(globalThis, "window", savedWindow);
  else Reflect.deleteProperty(globalThis, "window");
  if (savedDocument)
    Object.defineProperty(globalThis, "document", savedDocument);
  else Reflect.deleteProperty(globalThis, "document");
});

test("stopped Android audio detaches its abort handler before the next recording", async (t) => {
  const first = new AbortController();
  const recording = await openRecorder(first.signal, () => {});
  const clip = await recording.stop();
  assert.equal(clip.duration, 1000);
  assert.equal(clip.audible, true);
  assert.equal(validRecording(clip.audio), true);
  const second = await openRecorder(new AbortController().signal, () => {});
  t.after(() => second.cancel());
  first.abort();
  recording.cancel();
  assert.equal(
    requests.filter((action) => action === "recording.cancel").length,
    0,
  );
});

test("canceling a pending Android permission request settles it and permits a new capture", async (t) => {
  startReply = null;
  const controller = new AbortController();
  const pending = openRecorder(controller.signal, () => {});
  controller.abort();
  await assert.rejects(pending, (error) => error === controller.signal.reason);
  startReply = { success: true };
  const next = await openRecorder(new AbortController().signal, () => {});
  t.after(() => next.cancel());
  assert.equal(pendingStart, undefined);
});

test("native background cancellation is distinct from permission denial", async (t) => {
  startReply = { success: false, cancelled: true };
  await assert.rejects(
    openRecorder(new AbortController().signal, () => {}),
    (error) => error instanceof UiError && error.key === "speechCancelled",
  );
  startReply = { success: true };
  const next = await openRecorder(new AbortController().signal, () => {});
  t.after(() => next.cancel());
});

test("denied Android microphone permission does not prevent a later retry", async (t) => {
  startReply = { success: false, denied: true };
  await assert.rejects(
    openRecorder(new AbortController().signal, () => {}),
    (error) => error instanceof UiError && error.key === "speechMicDenied",
  );
  startReply = { success: true };
  const next = await openRecorder(new AbortController().signal, () => {});
  t.after(() => next.cancel());
});

test("late Android level updates from a stopped recording are ignored", async (t) => {
  t.mock.timers.enable({ apis: ["setInterval"] });
  delayProgress = true;
  const progress = t.mock.fn();
  const first = await openRecorder(new AbortController().signal, progress);
  t.mock.timers.tick(100);
  assert.notEqual(pendingProgress, undefined);
  await first.stop();
  const next = await openRecorder(new AbortController().signal, () => {});
  t.after(() => next.cancel());
  reply(pendingProgress!, { success: true, seconds: 22, level: 1 });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(progress.mock.callCount(), 0);
});
