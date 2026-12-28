import assert from "node:assert/strict";
import test from "node:test";
import { effectScope, ref } from "vue";
import { useCopy } from "../.generated/site/.vitepress/theme/useCopy.mjs";

function setup(t) {
  const scope = effectScope();
  const source = ref("Installation");
  const writes = [];
  const clipboard = {
    writeText(text) {
      const pending = Promise.withResolvers();
      writes.push({ text, ...pending });
      return pending.promise;
    },
  };
  Object.defineProperty(navigator, "clipboard", { value: clipboard, configurable: true });
  t.after(() => {
    scope.stop();
    delete navigator.clipboard;
  });
  return { source, writes, ...scope.run(() => useCopy(() => source.value)) };
}

test("copy feedback belongs to the current document and expires after the last click", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { source, writes, copy, status } = setup(t);
  let done = copy();
  assert.equal(writes[0].text, "Installation");
  writes[0].resolve();
  await done;
  assert.equal(status.value, "copied");
  t.mock.timers.tick(1000);
  done = copy();
  writes[1].resolve();
  await done;
  t.mock.timers.tick(1000);
  assert.equal(status.value, "copied");
  source.value = "CLI";
  assert.equal(status.value, undefined);
  done = copy();
  assert.equal(writes[2].text, "CLI");
  writes[2].reject(new Error("Clipboard permission denied"));
  await done;
  assert.equal(status.value, "copyFailed");
  t.mock.timers.tick(1800);
  assert.equal(status.value, undefined);
});

test("a late clipboard response cannot mark another page or override a newer result", async t => {
  const { source, writes, copy, status } = setup(t);
  const first = copy();
  source.value = "CLI";
  writes[0].resolve();
  await first;
  assert.equal(status.value, undefined);
  const second = copy();
  const third = copy();
  writes[2].resolve();
  await third;
  writes[1].reject(new Error("Old request"));
  await second;
  assert.equal(status.value, "copied");
});
