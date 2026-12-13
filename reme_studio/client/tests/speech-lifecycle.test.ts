import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import { BrowserStorage } from "../src/browser-host.ts";
import { ClientController } from "../src/controller.ts";
import { ReMeClient } from "../src/reme-client.ts";
import { SpeechController } from "../src/speech-controller.ts";
import { defaultSettings } from "../src/settings.ts";
import { encodeWave } from "../src/speech.ts";
import { UiError } from "../src/i18n.ts";
import { clientInfo, message, snapshot } from "./fixtures.ts";
import type { StreamChunk, StudioCommand } from "../src/protocol.ts";

const flush = () => new Promise((resolve) => setImmediate(resolve));

test("permission focus loss preserves startup, while hiding or interrupting recording cancels it", async (t) => {
  const storage = new BrowserStorage();
  t.mock.method(storage, "flush", async () => {});
  const controller = new ClientController(storage, () => {});
  t.after(() => controller.close());
  t.mock.method(ReMeClient.prototype, "call", async (job: string) => {
    assert.equal(job, "service_info");
    return { ...clientInfo, jobs: [...clientInfo.jobs, "asr"] };
  });
  t.mock.method(
    ReMeClient.prototype,
    "stream",
    async (
      job: string,
      _body: object,
      signal: AbortSignal,
      receive: (chunk: StreamChunk) => void,
    ) => {
      assert.equal(job, "watch_agent_session");
      receive({ chunk_type: "data", chunk: snapshot() });
      await new Promise<void>((resolve) =>
        signal.addEventListener("abort", () => resolve(), { once: true }),
      );
    },
  );
  controller.setChatVisible(true);
  controller.start();
  await flush();
  controller.speech.rendererReady(true, "renderer");
  controller.speech.beginCapture("permission");
  controller.setChatFocused(false);
  assert.equal(controller.state.speech.capture?.id, "permission");
  controller.setChatFocused(true);
  controller.speech.recording("permission");
  controller.setChatFocused(false);
  assert.equal(controller.state.speech.capture, null);

  controller.speech.beginCapture("background");
  controller.setChatVisible(false);
  assert.equal(controller.state.speech.capture, null);
  controller.setChatVisible(true);
  controller.speech.beginCapture("retry");
  controller.speech.recording("retry");
  assert.equal(controller.state.speech.capture?.phase, "recording");
});

function speechFixture(t: TestContext) {
  const client = new ReMeClient("http://127.0.0.1:2333");
  const commands: StudioCommand[] = [];
  const speech = new SpeechController(
    () => ({
      sessionId: "session",
      connected: true,
      chatVisible: true,
      visible: true,
      settings: { ...defaultSettings },
    }),
    () => client,
    () => {},
    (command) => commands.push(command),
  );
  speech.configure(true, true, "test");
  speech.rendererReady(true, "renderer");
  t.after(() => speech.close());
  return { speech, client, commands };
}

test("late canceled recognition cannot clear the next recording", async (t) => {
  const { speech, client } = speechFixture(t);
  let resolve!: (text: string) => void;
  let asrSignal: AbortSignal | undefined;
  t.mock.method(client, "call", async (_job, _body, signal) => {
    asrSignal = signal;
    return new Promise<string>((yes) => {
      resolve = yes;
    });
  });
  speech.beginCapture("first");
  speech.recording("first");
  const recognizing = speech.transcribe(
    "first",
    encodeWave(new Int16Array(1600)),
  );
  speech.cancelCapture("first");
  speech.beginCapture("second");
  resolve("Canceled result");
  await assert.rejects(
    recognizing,
    (error) => error instanceof UiError && error.key === "speechCancelled",
  );
  assert.equal(asrSignal?.aborted, true);
  assert.equal(speech.state.capture?.id, "second");
  speech.cancelCapture("first");
  assert.equal(speech.state.capture?.id, "second");
});

test("stopping narration ignores late audio and leaves the microphone available", async (t) => {
  const { speech, client, commands } = speechFixture(t);
  let resolve!: (audio: object) => void;
  t.mock.method(
    client,
    "call",
    async () =>
      new Promise<object>((yes) => {
        resolve = yes;
      }),
  );
  speech.speak(message({ content: "Read this reply" }));
  speech.stop();
  speech.beginCapture("after-playback");
  resolve({ audio: "AAAA", format: "wav", sample_rate: 16000, is_last: true });
  await flush();
  assert.equal(
    commands.some((command) => command.type === "speech.play"),
    false,
  );
  assert.equal(speech.state.capture?.id, "after-playback");
  assert.equal(speech.state.ready, true);
});

test("playback failure followed by stop can record and narrate again", async (t) => {
  const { speech, client, commands } = speechFixture(t);
  t.mock.method(client, "call", async () => ({
    audio: "AAAA",
    format: "wav",
    sample_rate: 16000,
    is_last: true,
  }));
  speech.speak(message({ content: "Read this reply" }));
  await flush();
  const first = speech.state.playback!.id;
  speech.report(first, "failed");
  assert.equal(speech.state.playback?.phase, "error");
  speech.stop();
  speech.beginCapture("after-failure");
  speech.recording("after-failure");
  speech.cancelCapture("after-failure");
  speech.speak(message({ content: "Read the next reply" }));
  await flush();
  const next = speech.state.playback!.id;
  assert.notEqual(next, first);
  speech.report(first, "ended");
  speech.report(next, "started");
  assert.equal(speech.state.playback?.phase, "playing");
  assert.equal(
    commands.filter((command) => command.type === "speech.play").length,
    2,
  );
});

test("an old renderer's cleanup cannot disable a replacement or cancel its microphone", (t) => {
  const { speech } = speechFixture(t);
  speech.rendererReady(true, "new-renderer");
  speech.beginCapture("new-capture");
  speech.rendererReady(false, "renderer");
  assert.equal(speech.state.ready, true);
  assert.equal(speech.state.capture?.id, "new-capture");
  speech.rendererReady(false, "new-renderer");
  assert.equal(speech.state.ready, false);
  assert.equal(speech.state.capture, null);
});
