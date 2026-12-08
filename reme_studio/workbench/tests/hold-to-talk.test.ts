import assert from "node:assert/strict";
import test from "node:test";
import { HoldToTalk } from "../src/mobile/hold-to-talk.ts";

function recording() {
  const calls: string[] = [];
  const phases: string[] = [];
  const captured = new Set<number>();
  const target = {
    setPointerCapture: (id: number) => captured.add(id),
    hasPointerCapture: (id: number) => captured.has(id),
    releasePointerCapture(id: number) {
      captured.delete(id);
      gesture.interrupt({ pointerId: id });
    },
  };
  const gesture = new HoldToTalk({
    tap: () => calls.push("tap"),
    start: () => calls.push("start"),
    finish: () => calls.push("finish"),
    cancel: () => calls.push("cancel"),
    change: (phase) => phases.push(phase),
  });
  const pointer = (id = 1, x = 40, y = 500, isPrimary = true) => ({
    pointerId: id,
    clientX: x,
    clientY: y,
    isPrimary,
    button: 0,
    currentTarget: target,
    preventDefault() {},
  });
  return { gesture, calls, phases, captured, pointer };
}

test("a short tap edits text without opening a microphone", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { gesture, calls, captured, pointer } = recording();
  gesture.press(pointer());
  t.mock.timers.tick(200);
  gesture.release(pointer());
  t.mock.timers.tick(1000);
  assert.deepEqual(calls, ["tap"]);
  assert.equal(captured.size, 0);
});

test("holding starts once and releasing finishes once despite the resulting lost-capture event", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { gesture, calls, captured, pointer } = recording();
  gesture.press(pointer());
  t.mock.timers.tick(360);
  assert.deepEqual(calls, ["start"]);
  gesture.release(pointer());
  gesture.interrupt(pointer());
  assert.deepEqual(calls, ["start", "finish"]);
  assert.equal(captured.size, 0);
});

test("a WebKit click without pointerup settles the tap before the hold timer starts recording", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { gesture, calls, captured, pointer } = recording();
  gesture.press(pointer());
  gesture.tapIfPending(pointer(2));
  assert.deepEqual(calls, []);
  gesture.tapIfPending(pointer());
  gesture.release(pointer());
  gesture.tapIfPending(pointer());
  t.mock.timers.tick(1000);
  assert.deepEqual(calls, ["tap"]);
  assert.equal(captured.size, 0);
});

test("sliding up switches to cancel and releasing discards the recording", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { gesture, calls, phases, pointer } = recording();
  gesture.press(pointer());
  t.mock.timers.tick(360);
  gesture.move(pointer(1, 40, 430));
  assert.deepEqual(phases, ["pending", "holding", "canceling"]);
  gesture.release(pointer(1, 40, 430));
  assert.deepEqual(calls, ["start", "cancel"]);
});

test("sliding back restores release to send without starting another recording", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { gesture, calls, phases, pointer } = recording();
  gesture.press(pointer());
  t.mock.timers.tick(360);
  gesture.move(pointer(1, 40, 430));
  gesture.move(pointer(1, 40, 470));
  assert.equal(phases.at(-1), "holding");
  gesture.release(pointer());
  assert.deepEqual(calls, ["start", "finish"]);
});

test("dragging before the hold threshold leaves the microphone closed", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { gesture, calls, captured, pointer } = recording();
  gesture.press(pointer());
  gesture.move(pointer(1, 70, 500));
  t.mock.timers.tick(1000);
  gesture.release(pointer());
  assert.deepEqual(calls, []);
  assert.equal(captured.size, 0);
});

test("changing pages, hiding the app or interrupting a touch cancels its recording", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { gesture, calls, captured, pointer } = recording();
  gesture.press(pointer());
  gesture.cancel();
  t.mock.timers.tick(1000);
  assert.deepEqual(calls, []);
  gesture.press(pointer());
  t.mock.timers.tick(360);
  gesture.cancel();
  gesture.release(pointer());
  assert.deepEqual(calls, ["start", "cancel"]);
  assert.equal(captured.size, 0);
});

test("other fingers cannot replace, release or cancel the owning touch", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { gesture, calls, phases, pointer } = recording();
  gesture.press(pointer());
  gesture.press(pointer(2, 80, 500, false));
  t.mock.timers.tick(360);
  gesture.move(pointer(2, 80, 400, false));
  gesture.release(pointer(2));
  gesture.interrupt(pointer(2));
  assert.equal(phases.at(-1), "holding");
  gesture.release(pointer());
  assert.deepEqual(calls, ["start", "finish"]);
});

test("an actual capture interruption cancels without sending or focusing text", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { gesture, calls, captured, pointer } = recording();
  gesture.press(pointer());
  t.mock.timers.tick(360);
  captured.clear();
  gesture.interrupt(pointer());
  gesture.release(pointer());
  assert.deepEqual(calls, ["start", "cancel"]);
});

test("slide and release follow the owning pointer rather than changing DOM capture flags", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { gesture, calls, phases, captured, pointer } = recording();
  gesture.press(pointer());
  t.mock.timers.tick(360);
  captured.clear();
  gesture.move(pointer(1, 40, 430));
  assert.equal(phases.at(-1), "canceling");
  gesture.release(pointer(1, 40, 430));
  assert.deepEqual(calls, ["start", "cancel"]);
});

test("a release above the field cancels even without a final pointermove", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { gesture, calls, pointer } = recording();
  gesture.press(pointer());
  t.mock.timers.tick(360);
  gesture.release(pointer(1, 40, 410));
  assert.deepEqual(calls, ["start", "cancel"]);
});
