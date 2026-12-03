import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import {
  CaptureSession,
  type ReleaseAction,
} from "../src/speech/capture-session.ts";
import { MAX_RECORD_MS } from "../../client/src/speech.ts";
import { serializeError, UiError } from "../../client/src/i18n.ts";
import type { Recorder } from "../src/speech/recorder.ts";
import type { StudioAction } from "../../client/src/protocol.ts";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((yes, no) => {
    resolve = yes;
    reject = no;
  });
  return { promise, resolve, reject };
}

const flush = () => new Promise((resolve) => setImmediate(resolve));

function recording(t: TestContext) {
  const inserted: Array<[string, ReleaseAction | undefined]> = [];
  const errors: unknown[] = [];
  const actions: StudioAction[] = [];
  const clip = { audio: new Uint8Array([1, 2]), duration: 1200, audible: true };
  const recorder = {
    stop: t.mock.fn(async () => clip),
    cancel: t.mock.fn(),
  };
  const open = t.mock.fn(
    async (
      _signal: AbortSignal,
      _progress: (seconds: number, level: number) => void,
    ): Promise<Recorder> => recorder,
  );
  const transcribe = t.mock.fn(
    async (_request: { id: string; audio: Uint8Array }) => ({
      text: "A new message",
    }),
  );
  const session = new CaptureSession({
    action: async (action) => {
      actions.push(action);
    },
    openRecorder: (signal, progress) => open(signal, progress),
    transcribe: (request) => transcribe(request),
    insert: (text, send) => inserted.push([text, send]),
    fail: (error) => {
      if (error) errors.push(error);
    },
    change: () => {},
  });
  t.after(() => session.cancel());
  return {
    session,
    recorder,
    open,
    transcribe,
    inserted,
    errors,
    actions,
    clip,
  };
}

test("repeated finish and cancel leave the next recording usable", async (t) => {
  const { session, recorder, transcribe, inserted, open } = recording(t);
  await session.start({ releaseAction: "send" });
  await Promise.all([session.finish(), session.finish()]);
  assert.equal(recorder.stop.mock.callCount(), 1);
  assert.equal(transcribe.mock.callCount(), 1);
  assert.deepEqual(inserted, [["A new message", "send"]]);
  session.cancel();
  await session.start();
  assert.equal(open.mock.callCount(), 2);
  assert.equal(session.state.phase, "recording");
});

test("a draft recording keeps its release action through transcription", async (t) => {
  const { session, transcribe, inserted } = recording(t);
  const transcript = deferred<{ text: string }>();
  transcribe.mock.mockImplementationOnce(() => transcript.promise);
  await session.start({ releaseAction: "draft" });
  const done = session.finish();
  await flush();
  assert.equal(session.state.releaseAction, "draft");
  transcript.resolve({ text: "added text" });
  await done;
  assert.deepEqual(inserted, [["added text", "draft"]]);
  assert.equal(session.state.releaseAction, undefined);
});

test("canceling while permission opens disposes late audio without disturbing a new recording", async (t) => {
  const { session, recorder, open, errors, inserted } = recording(t);
  const permission = deferred<Recorder>();
  const late = { stop: t.mock.fn(recorder.stop), cancel: t.mock.fn() };
  open.mock.mockImplementationOnce(() => permission.promise);
  const first = session.start({ releaseAction: "send" });
  await flush();
  session.cancel();
  await session.start();
  permission.resolve(late);
  await first;
  assert.equal(late.cancel.mock.callCount(), 1);
  assert.equal(session.state.phase, "recording");
  assert.deepEqual(errors, []);
  assert.deepEqual(inserted, []);
});

test("an old recorder's failure and progress cannot overwrite a new capture", async (t) => {
  const { session, open, errors } = recording(t);
  const permission = deferred<Recorder>();
  open.mock.mockImplementationOnce(() => permission.promise);
  const first = session.start();
  await flush();
  const progress = open.mock.calls[0].arguments[1];
  session.cancel();
  await session.start();
  progress(18, 0.9);
  permission.reject(new UiError("speechMicDenied"));
  await first;
  assert.equal(session.state.phase, "recording");
  assert.equal(session.state.seconds, 0);
  assert.deepEqual(errors, []);
});

test("releasing before the microphone is ready cancels and permits an immediate retry", async (t) => {
  const { session, open, recorder, inserted } = recording(t);
  const permission = deferred<Recorder>();
  open.mock.mockImplementationOnce(() => permission.promise);
  const first = session.start({ releaseAction: "send" });
  await flush();
  await session.finish();
  assert.equal(session.state.phase, null);
  await session.start();
  permission.resolve(recorder);
  await first;
  assert.equal(session.state.phase, "recording");
  assert.deepEqual(inserted, []);
});

test("canceling transcription ignores its late result and cannot cancel the next capture", async (t) => {
  const { session, transcribe, inserted, errors } = recording(t);
  const transcript = deferred<{ text: string }>();
  transcribe.mock.mockImplementationOnce(() => transcript.promise);
  await session.start({ releaseAction: "send" });
  const finishing = session.finish();
  await flush();
  session.cancel();
  await session.start();
  transcript.resolve({ text: "Must not send" });
  await finishing;
  assert.equal(session.state.phase, "recording");
  assert.deepEqual(inserted, []);
  assert.deepEqual(errors, []);
});

test("canceling before stop runs cannot stop a later recording", async (t) => {
  const { session, recorder, inserted } = recording(t);
  await session.start();
  const finishing = session.finish();
  session.cancel();
  await session.start();
  await finishing;
  assert.equal(recorder.stop.mock.callCount(), 0);
  assert.equal(session.state.phase, "recording");
  assert.deepEqual(inserted, []);
});

test("the duration limit stops held audio but never transcribes or sends before release", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { session, recorder, transcribe, inserted } = recording(t);
  await session.start({ releaseAction: "send" });
  t.mock.timers.tick(MAX_RECORD_MS);
  await flush();
  assert.equal(session.state.limited, true);
  assert.equal(session.state.phase, "recording");
  assert.equal(recorder.stop.mock.callCount(), 1);
  assert.equal(transcribe.mock.callCount(), 0);
  assert.deepEqual(inserted, []);
  await session.finish();
  assert.equal(recorder.stop.mock.callCount(), 1);
  assert.deepEqual(inserted, [["A new message", "send"]]);
});

test("sliding to cancel at the duration limit discards the prepared recording", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { session, transcribe, inserted } = recording(t);
  await session.start({ releaseAction: "send" });
  t.mock.timers.tick(MAX_RECORD_MS);
  await flush();
  session.cancel();
  await session.finish();
  assert.equal(transcribe.mock.callCount(), 0);
  assert.deepEqual(inserted, []);
  await session.start({ releaseAction: "send" });
  assert.equal(session.state.limited, false);
  assert.equal(session.state.phase, "recording");
});

test("tapped recordings still finish automatically at the duration limit", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { session, inserted } = recording(t);
  await session.start();
  t.mock.timers.tick(MAX_RECORD_MS);
  await flush();
  assert.equal(session.state.phase, null);
  assert.deepEqual(inserted, [["A new message", undefined]]);
});

test("a failed transcript or microphone leaves recording ready for retry", async (t) => {
  const { session, open, transcribe, errors } = recording(t);
  open.mock.mockImplementationOnce(async () => {
    throw new UiError("speechMicDenied");
  });
  await session.start();
  assert.equal(session.state.phase, null);
  transcribe.mock.mockImplementationOnce(async () => ({
    text: "",
    error: serializeError(new UiError("speechInvalidTranscript")),
  }));
  await session.start();
  await session.finish();
  assert.equal(session.state.phase, null);
  assert.equal(errors.length, 2);
  await session.start();
  assert.equal(session.state.phase, "recording");
});

test("a short release explains why no message was sent, while sliding to cancel stays quiet", async (t) => {
  const { session, clip, transcribe, inserted } = recording(t);
  clip.duration = 100;
  await session.start({ releaseAction: "send" });
  await session.finish();
  assert.equal(session.state.notice, "speechTooShort");
  await session.start({ releaseAction: "send" });
  session.cancel();
  assert.equal(session.state.notice, null);
  assert.equal(transcribe.mock.callCount(), 0);
  assert.deepEqual(inserted, []);
});

test("silence and empty recognition show a notice without submitting, and clear on retry", async (t) => {
  const { session, clip, transcribe, inserted } = recording(t);
  clip.audible = false;
  await session.start();
  await session.finish();
  assert.equal(session.state.notice, "speechNoInput");
  assert.equal(transcribe.mock.callCount(), 0);
  clip.audible = true;
  transcribe.mock.mockImplementationOnce(async () => ({ text: " " }));
  await session.start();
  assert.equal(session.state.notice, null);
  await session.finish();
  assert.equal(session.state.notice, "speechNoInput");
  assert.deepEqual(inserted, []);
});

test("a keyboard hold reaches its limit without submitting until its own key is released", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { session, inserted } = recording(t);
  await session.start({ held: true, heldModifier: "Meta" });
  t.mock.timers.tick(MAX_RECORD_MS);
  await flush();
  assert.equal(session.releaseKey("ShiftLeft", "Shift"), false);
  assert.deepEqual(inserted, []);
  assert.equal(session.releaseKey("MetaLeft", "Meta"), true);
  await flush();
  assert.deepEqual(inserted, [["A new message", undefined]]);
});

test("a pointer hold is not released by unrelated keyboard events", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { session, inserted } = recording(t);
  await session.start({ held: true });
  assert.equal(session.releaseKey("KeyR", "r"), false);
  t.mock.timers.tick(MAX_RECORD_MS);
  await flush();
  assert.deepEqual(inserted, []);
  await session.finish();
  assert.deepEqual(inserted, [["A new message", undefined]]);
});

test("a stop failure at the duration limit clears the hold and allows recording again", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { session, recorder, errors } = recording(t);
  recorder.stop.mock.mockImplementationOnce(async () => {
    throw new UiError("speechMicFailed");
  });
  await session.start({ releaseAction: "send" });
  t.mock.timers.tick(MAX_RECORD_MS);
  await flush();
  assert.equal(session.state.phase, null);
  assert.equal(session.state.limited, false);
  assert.equal(errors.length, 1);
  await session.start({ releaseAction: "send" });
  assert.equal(session.state.phase, "recording");
});
