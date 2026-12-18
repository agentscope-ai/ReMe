import assert from "node:assert/strict";
import test from "node:test";
import { tagFilePage, tagPagerLocation } from "../src/knowledge/model.ts";

test("tag pagination follows the visible file list in each layout", () => {
  assert.equal(tagPagerLocation(2, true), "timeline");
  assert.equal(tagPagerLocation(2, false), "tree");
  assert.equal(tagPagerLocation(1, true), null);
  assert.equal(tagPagerLocation(1, false), null);
});

test("tag files keep the requested page while it still exists", () => {
  assert.deepEqual(tagFilePage(1, 2), { page: 1, pages: 2 });
  assert.deepEqual(tagFilePage(2, 2), { page: 2, pages: 2 });
});

test("tag files fall back to the last remaining page after a refresh", () => {
  assert.deepEqual(tagFilePage(3, 2), { page: 2, pages: 2 });
  assert.deepEqual(tagFilePage(2, 1), { page: 1, pages: 1 });
});

test("an empty tag result settles on page one", () => {
  assert.deepEqual(tagFilePage(2, 0), { page: 1, pages: 1 });
  assert.deepEqual(tagFilePage(1, 0), { page: 1, pages: 1 });
});
