import assert from "node:assert/strict";
import test from "node:test";
import { mobileHistory, visitMobile } from "../src/mobile/history.ts";
import type { NavigationLocation } from "../src/navigation-history.ts";

const home: NavigationLocation = { page: "remy", values: {} };
const settings: NavigationLocation = { page: "settings", values: {} };
test("long mobile navigation retains chat and the most recent destinations", () => {
  let history = mobileHistory(home);
  for (let n = 1; n <= 150; n++)
    history = visitMobile(
      history,
      { page: "knowledge", values: { selected: `note-${n}.md` } },
      true,
    );
  assert.equal(history.index, 99);
  assert.equal(history.entries.length, 100);
  assert.deepEqual(history.entries[0], home);
  assert.equal(history.entries[1].values.selected, "note-52.md");
  assert.equal(history.entries[history.index].values.selected, "note-150.md");
});

test("returning home ends the mobile trail even with parked inbox selections", () => {
  let history = visitMobile(mobileHistory(home), settings);
  history = visitMobile(history, {
    ...settings,
    values: { section: "connectionSettings" },
  });
  history = visitMobile(history, settings);
  assert.deepEqual(history.entries, [home, settings]);
  const chat = { ...home, values: { reminder: "last read" } };
  assert.deepEqual(visitMobile(history, chat), { entries: [chat], index: 0 });
});
test("a linked file returns to its opener with filters intact", () => {
  const list: NavigationLocation = {
    page: "notebook",
    values: { query: "notes", offset: 20 },
  };
  const detail = {
    ...list,
    values: { ...list.values, selection: { todo: "n1" } },
  };
  const file: NavigationLocation = {
    page: "knowledge",
    values: { selected: "notes.md" },
  };
  const history = visitMobile(
    visitMobile(visitMobile(mobileHistory(home), list), detail),
    file,
    true,
  );
  assert.deepEqual(history.entries, [home, list, detail, file]);
  const reopened = visitMobile(visitMobile(history, detail, true), file, true);
  assert.deepEqual(reopened.entries, [home, list, detail, file, detail, file]);
  assert.deepEqual(
    visitMobile(
      mobileHistory(home),
      { ...settings, values: { section: "speechSettings" } },
      true,
    ).entries.length,
    2,
  );
});
test("a direct reminder supplies a list, and filter or peer tab changes replace the current screen", () => {
  const reminder: NavigationLocation = {
    page: "remy",
    values: { section: "reminders", reminder: "r1" },
  };
  assert.deepEqual(mobileHistory(reminder).entries, [
    home,
    { page: "remy", values: { section: "reminders" } },
    reminder,
  ]);
  const directory: NavigationLocation = { page: "tasks", values: {} };
  const task: NavigationLocation = {
    page: "tasks",
    values: { location: { agentName: "tester", section: "chat" } },
  };
  const peer = {
    ...task,
    values: { location: { agentName: "tester", section: "manage" } },
  };
  const history = visitMobile(
    visitMobile(mobileHistory(directory), task),
    peer,
  );
  assert.deepEqual(history.entries, [home, directory, peer]);
});
