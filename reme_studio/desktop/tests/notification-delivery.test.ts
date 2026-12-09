import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test, { type TestContext } from "node:test";
import { ClientController } from "../../client/src/controller.ts";
import type { SystemNotice } from "../../client/src/notifications.ts";
import type { SettingsUpdate, StreamChunk } from "../../client/src/protocol.ts";
import { ReMeClient } from "../../client/src/reme-client.ts";
import { clientInfo, message, snapshot } from "../../client/tests/fixtures.ts";
import { BehaviorController } from "../src/main/behavior.ts";
import { Storage } from "../src/main/storage.ts";

const reminder = message({
  id: "proactive-reminder",
  session_id: "session",
  origin_session_id: "session",
  role: "assistant",
  source: "proactive",
  content: "The requested report is ready.",
  completed: true,
  delivery: "immediate",
  notification_eligible: true,
});

async function setup(t: TestContext, preferences: SettingsUpdate = {}) {
  const directory = await mkdtemp(path.join(tmpdir(), "reme-notice-test-"));
  const storage = new Storage(directory);
  await storage.profile.preferences({ notifications: true, ...preferences });
  const outcomes = new Map<string, (submitted: boolean) => void>();
  const notices: SystemNotice[] = [];
  const requests: unknown[] = [];
  let update: (chunk: StreamChunk) => void = () => assert.fail("Missing watch");
  t.mock.method(ReMeClient.prototype, "call", async () => clientInfo);
  t.mock.method(
    ReMeClient.prototype,
    "stream",
    async (
      job: string,
      body: unknown,
      signal: AbortSignal,
      listener: (chunk: StreamChunk) => void,
    ) => {
      if (job === "ask_agent") {
        requests.push(body);
        listener({
          chunk_type: "reply_end",
          chunk: {
            status: "completed",
            session_id: "session",
            turn_id: "explain",
          },
        });
        return;
      }
      assert.equal(job, "watch_agent_session");
      update = listener;
      listener({ chunk_type: "data", chunk: snapshot() });
      await new Promise<void>((resolve) => {
        if (signal.aborted) resolve();
        else signal.addEventListener("abort", () => resolve(), { once: true });
      });
    },
  );
  const manifest = JSON.parse(
    await readFile(
      new URL("../assets/remy/manifest.json", import.meta.url),
      "utf8",
    ),
  );
  const controller = new ClientController(
    storage,
    () => {},
    new BehaviorController(manifest),
    {
      status: () => "available",
      show(notice, done) {
        notices.push(notice);
        outcomes.set(notice.id, done);
      },
    },
  );
  t.after(async () => {
    await controller.close();
    await rm(directory, { recursive: true, force: true });
  });
  controller.setCompanionReady(true);
  controller.start();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(controller.state.chatConnection, "connected");
  return {
    controller,
    notices,
    requests,
    receive() {
      update({ chunk_type: "data", chunk: snapshot([reminder]) });
    },
    resolve(submitted: boolean) {
      const notice = notices.at(-1);
      assert.ok(notice);
      outcomes.get(notice.id)!(submitted);
      controller.interact();
    },
  };
}

test("background system notifications take precedence and open the original unread reminder", async (t) => {
  const { controller, notices, requests, receive, resolve } = await setup(t);
  receive();
  assert.equal(notices.length, 1);
  assert.equal(controller.state.surface, null);
  resolve(true);
  assert.equal(controller.state.surface, null);
  assert.equal(controller.state.unread, 1);

  assert.equal(controller.openNotice(notices[0]), true);
  controller.setChatVisible(true);
  controller.setChatFocused(true);
  assert.deepEqual(controller.state.focusTarget, {
    kind: "message",
    id: reminder.id,
  });
  assert.equal(controller.state.unread, 1);

  controller.markRead("session", [reminder.id]);
  assert.equal(controller.state.unread, 0);
  await controller.explain({ kind: "message", id: reminder.id });
  assert.deepEqual(controller.state.focusTarget, { kind: "conversation" });
  assert.equal(requests.length, 1);
  assert.match(
    (requests[0] as { query: string }).query,
    /The requested report is ready/,
  );
  assert.equal(notices.length, 1);
});

test("system delivery failure falls back to the companion once", async (t) => {
  const { controller, notices, receive, resolve } = await setup(t);
  receive();
  resolve(false);
  assert.equal(controller.state.surface?.kind, "message");
  assert.equal(notices.length, 1);
  controller.interact();
  assert.equal(notices.length, 1);
});

test("old notifications open retained reminders and can explain them in the current conversation", async (t) => {
  const { controller, notices, receive, requests } = await setup(t);
  receive();
  assert.equal(
    controller.openNotice({
      ...notices[0],
      sessionId: "old-session",
      messageId: "old-reminder",
    }),
    true,
  );
  assert.deepEqual(controller.state.focusTarget, {
    kind: "reminders",
    id: "old-reminder",
    sessionId: "old-session",
  });
  const read = t.mock.method(controller, "workspace", async () => ({
    success: true,
    answer: {
      message: {
        id: "old-reminder",
        session_id: "old-session",
        content: "The archived report is ready.",
      },
    },
    metadata: {},
  }));
  await controller.explain({ kind: "message", id: "old-reminder" });
  assert.deepEqual(read.mock.calls[0].arguments, [
    { type: "reminder", agentName: "Remy", id: "old-reminder" },
  ]);
  assert.deepEqual(controller.state.focusTarget, { kind: "conversation" });
  assert.match(
    (requests[0] as { query: string }).query,
    /The archived report is ready/,
  );
});

test("system delivery failure without a companion leaves an unread reminder", async (t) => {
  const { controller, notices, receive, resolve } = await setup(t, {
    companionReminders: false,
  });
  receive();
  resolve(false);
  controller.interact();
  assert.equal(controller.state.surface, null);
  assert.equal(controller.state.unread, 1);
  assert.equal(notices.length, 1);
});

test("foreground Remy and quiet hours keep immediate reminders in the transcript", async (t) => {
  await t.test("foreground conversation", async (subtest) => {
    const { controller, notices, receive } = await setup(subtest);
    controller.setChatVisible(true);
    controller.setChatFocused(true);
    receive();
    assert.equal(controller.state.surface, null);
    assert.equal(notices.length, 0);
    assert.equal(controller.state.unread, 1);
  });

  await t.test("quiet mode", async (subtest) => {
    const { controller, notices, receive } = await setup(subtest, {
      quietUntil: Date.now() + 60_000,
    });
    receive();
    await controller.settings({ quietUntil: 0 });
    assert.equal(controller.state.surface, null);
    assert.equal(notices.length, 0);
    assert.equal(controller.state.unread, 1);
  });
});

test("desktop companion visibility and its reminder preference are independent", async (t) => {
  const { controller, notices, receive } = await setup(t, {
    companionReminders: false,
    notifications: false,
  });
  receive();
  assert.equal(controller.state.surface, null);
  await controller.settings({ companionReminders: true });
  assert.equal(controller.state.surface?.kind, "message");
  assert.equal(notices.length, 0);
});
