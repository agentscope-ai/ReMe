import assert from "node:assert/strict";
import test from "node:test";
import { menuBounds } from "../src/context-menu-layout.ts";

const layout = { width: 390, height: 844 };
const safe = { top: 54, right: 20, bottom: 34, left: 12 };

test("floating menus stay inside cutouts and the home gesture area", () => {
  assert.deepEqual(menuBounds({ left: 0, top: 0, ...layout }, layout, safe), {
    left: 20,
    top: 62,
    width: 342,
    height: 740,
  });
});

test("the keyboard viewport and native safe area are intersected rather than added twice", () => {
  assert.deepEqual(
    menuBounds({ left: 0, top: 0, width: 390, height: 450 }, layout, safe),
    {
      left: 20,
      top: 62,
      width: 342,
      height: 380,
    },
  );
  assert.deepEqual(
    menuBounds({ left: 30, top: 120, width: 300, height: 400 }, layout, safe),
    {
      left: 38,
      top: 128,
      width: 284,
      height: 384,
    },
  );
});
