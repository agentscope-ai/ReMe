import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  notebookPayload,
  normalizeProject,
  projectNameError,
  projectValue,
} from "../src/notebook.ts";

const names: {
  valid: string[];
  invalid: string[];
  normalized: { input: string; output: string }[];
} = JSON.parse(
  readFileSync(
    new URL(
      "../../../tests/fixtures/notebook_project_names.json",
      import.meta.url,
    ),
    "utf8",
  ),
);

test("project normalization matches shared server examples", () => {
  for (const entry of names.normalized) {
    assert.equal(normalizeProject(entry.input), entry.output);
    for (const kind of ["todo", "idea"] as const)
      assert.equal(
        notebookPayload({
          type: "notebook",
          kind,
          action: "list",
          project: entry.input,
        }).project,
        entry.output,
      );
  }
  assert.equal(projectValue("\u0085\ufeff默认\ufeff\u0085", "zh"), "default");
});

test("project assignments accept portable names without enforcing English or snake_case", () => {
  for (const project of names.valid) {
    assert.equal(projectNameError(project), null, project);
    for (const kind of ["todo", "idea"] as const)
      assert.equal(
        notebookPayload({
          type: "notebook",
          kind,
          action: "create",
          text: "record",
          project,
        }).project,
        normalizeProject(project),
      );
  }
});

test("project operations reject nonportable folder names before transport", () => {
  for (const project of [
    ...names.invalid,
    "a".repeat(256),
    "中".repeat(86),
    "📚".repeat(64),
    "bad\ud800",
  ]) {
    assert.ok(projectNameError(project), JSON.stringify(project));
    for (const kind of ["todo", "idea"] as const) {
      assert.throws(() =>
        notebookPayload({
          type: "notebook",
          kind,
          action: "create",
          text: "record",
          project,
        }),
      );
      assert.throws(() =>
        notebookPayload({
          type: "notebook",
          kind,
          action: "update",
          id: "record",
          project,
        }),
      );
      assert.throws(() =>
        notebookPayload({ type: "notebook", kind, action: "list", project }),
      );
    }
  }
  for (const project of ["a".repeat(255), "中".repeat(85), "📚".repeat(63)])
    assert.equal(projectNameError(project), null);
});
