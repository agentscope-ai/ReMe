import {
  historyLimit,
  sameLocation,
  type HistoryPolicy,
  type NavigationHistory,
  type NavigationLocation,
  type NavigationValues,
} from "../navigation-history.ts";
import type { TaskLocation } from "../tasks/location.ts";

const home: NavigationLocation = { page: "remy", values: {} };

export function mobileHome({ page, values }: NavigationLocation) {
  return page === "remy" && (!values.section || values.section === "chat");
}

/** Stable screen identities with the full view state needed to restore each screen. */
function trail({ page, values }: NavigationLocation) {
  const screens: { key: string; location: NavigationLocation }[] = [];
  const add = (key: unknown[], state: NavigationValues) =>
    screens.push({
      key: JSON.stringify([page, ...key]),
      location: { page, values: state },
    });
  if (page === "knowledge" || page === "settings") {
    const key = page === "knowledge" ? "selected" : "section";
    const { [key]: selected, ...list } = values;
    add([], list);
    if (selected) add([selected], values);
  } else if (page === "notebook") {
    const kind = String(values.kind ?? "todo");
    const selection = values.selection as Record<string, string> | undefined;
    const { [kind]: selected, ...others } = selection ?? {};
    add([], selected ? { ...values, selection: others } : values);
    if (selected) add([kind, selected], values);
  } else {
    const task = values.location as
      (TaskLocation & { viaOverview?: true }) | undefined;
    const section =
      page === "tasks"
        ? (task?.section ?? "directory")
        : (values.section ?? "chat");
    const agent = task && "agentName" in task ? task.agentName : undefined;
    const key =
      task && "sourceId" in task
        ? [section, task.sourceId]
        : agent
          ? ["agent", agent]
          : [section];
    const mail = section === "remy-inbox" ? "inbox" : section;
    const itemKey =
      section === "reminders"
        ? "reminder"
        : mail === "inbox" || mail === "outbox"
          ? `${agent ?? "Remy"}:${mail}:selected`
          : "";
    const { [itemKey]: item, ...list } = values;
    if (page === "tasks" && section !== "directory") {
      const directory = { ...list };
      delete directory.location;
      add(["directory"], directory);
      if (task?.viaOverview)
        add(["overview"], { ...directory, location: { section: "overview" } });
    }
    add(key, item ? list : values);
    if (item) add([...key, section, item], values);
  }
  return screens;
}

export function visitMobile(
  history: NavigationHistory,
  location: NavigationLocation,
  direct = false,
): NavigationHistory {
  const current = history.entries[history.index];
  if (
    sameLocation(current, location) &&
    history.index === history.entries.length - 1
  )
    return history;
  if (mobileHome(location)) return { entries: [location], index: 0 };
  const entries = history.entries.slice(0, history.index + 1);
  const keys = entries.map((entry) => trail(entry).at(-1)!.key);
  const path = trail(location);
  const target = path.pop()!;
  const existing = keys.lastIndexOf(target.key);
  if (existing >= 0 && (!direct || existing === entries.length - 1))
    entries.splice(existing);
  else if (!direct) {
    for (const parent of path)
      if (!keys.includes(parent.key)) entries.push(parent.location);
  }
  entries.push(location);
  if (entries.length > historyLimit)
    entries.splice(1, entries.length - historyLimit);
  return { entries, index: entries.length - 1 };
}

export function mobileHistory(location: NavigationLocation): NavigationHistory {
  return visitMobile({ entries: [home], index: 0 }, location);
}

export const mobileStack: HistoryPolicy = {
  start: mobileHistory,
  record(history, location, linked) {
    const directSettingsEntry =
      location.page === "settings" &&
      Boolean(location.values.section) &&
      history.entries[history.index].page !== "settings";
    return visitMobile(history, location, linked || directSettingsEntry);
  },
  linkedDocument: ({ values }, target) => values.selected === target.path,
  syncBeforeTravel: (history, location) => visitMobile(history, location, true),
  discardForward: ({ entries, index }) => ({
    entries: entries.slice(0, index + 1),
    index,
  }),
};
