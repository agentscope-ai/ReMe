import assert from "node:assert/strict";
import test from "node:test";
import { flowAnchor } from "../src/proactive/flow.ts";

const origin = { left: 10, top: 40, width: 390, height: 900 };
const size = { width: 390, height: 900 };

test("a vertical track follows side markers rather than crossing mobile card content", () => {
  assert.deepEqual(
    flowAnchor({ left: 24, top: 69, width: 20, height: 20 }, origin, size),
    { x: 24, y: 39 },
  );
  assert.deepEqual(
    flowAnchor({ left: 24, top: 217, width: 20, height: 20 }, origin, size),
    { x: 24, y: 187 },
  );
  assert.deepEqual(
    flowAnchor({ left: 24, top: 537, width: 20, height: 20 }, origin, size),
    { x: 24, y: 507 },
  );
});

test("anchor positions account for CSS scaling and scroll offsets on either layout", () => {
  assert.deepEqual(
    flowAnchor(
      { left: 120, top: 40, width: 40, height: 40 },
      { left: 20, top: -100, width: 800, height: 1200 },
      { width: 400, height: 600 },
    ),
    { x: 60, y: 80 },
  );
  assert.deepEqual(
    flowAnchor(
      { left: 20, top: 30, width: 0, height: 0 },
      { left: 10, top: 10, width: 0, height: 0 },
      { width: 0, height: 0 },
    ),
    { x: 10, y: 20 },
  );
});
