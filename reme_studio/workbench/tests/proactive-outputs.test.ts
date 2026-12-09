import assert from "node:assert/strict";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import {
  localRecipients,
  outputPatch,
  outputTargets,
} from "../src/proactive/outputs.ts";
import { connections } from "../src/proactive/topology.ts";
import { overviewFixture, proactiveState } from "./proactive-fixtures.ts";

test("output edits send independent patches and local topology excludes remote recipients", () => {
  const overview = overviewFixture();
  const source = overview.sources[0];
  source.outputs = [
    {
      ...source.outputs[0],
      source: "codex_trace",
      kind: "trace",
      runtime_names: ["auto_memory"],
    },
    {
      ...source.outputs[0],
      source: "codex_dialogue",
      kind: "dialogue",
      runtime_names: ["auto_memory", "auto_fin"],
    },
    {
      ...source.outputs[0],
      source: "remote",
      remote_client: "cloud",
      runtime_names: ["auto_fin", "remote_only"],
    },
  ];
  const baseline = outputTargets(source);
  const draft = outputTargets(source);
  draft.codex_dialogue = [];
  assert.deepEqual(outputPatch(draft, baseline), { codex_dialogue: [] });
  assert.deepEqual(baseline.codex_dialogue, ["auto_memory", "auto_fin"]);
  assert.deepEqual(localRecipients(source), ["auto_memory", "auto_fin"]);
  assert.equal(
    connections(overview).filter((route) => route.sourceId === source.source_id)
      .length,
    2,
  );
  source.outputs[1].runtime_names = [];
  assert.deepEqual(localRecipients(source), ["auto_memory"]);
  assert.equal(
    connections(overview).filter((route) => route.sourceId === source.source_id)
      .length,
    1,
  );
});

test("source details show separate JSONL and Markdown recipients, destinations and errors", async (t) => {
  const server = await createServer({
    configFile: false,
    root: fileURLToPath(new URL("../../", import.meta.url)),
    server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  });
  t.after(() => server.close());
  const { default: SourceEditor } = await server.ssrLoadModule(
    "/workbench/src/proactive/source-editor.tsx",
  );
  const { HostContext } = await server.ssrLoadModule("/workbench/src/host.ts");
  const state = proactiveState();
  const source = structuredClone(state.proactive!.overview!.sources[0]);
  source.outputs = [
    {
      ...source.outputs[0],
      source: "codex_trace",
      kind: "trace",
      runtime_names: ["auto_memory"],
      pending_delivery_count: 2,
      last_error: "Trace upload failed",
    },
    {
      ...source.outputs[0],
      source: "codex_dialogue",
      kind: "dialogue",
      runtime_names: ["remote_memory"],
      remote_client: "cloud",
    },
  ];
  const page = renderToStaticMarkup(
    createElement(
      HostContext.Provider,
      { value: {} },
      createElement(SourceEditor, {
        state,
        source,
        agents: state.agents,
        onSave() {},
        onTask() {},
        onCreateTime() {},
      }),
    ),
  );
  assert.equal((page.match(/<fieldset/g) ?? []).length, 2);
  for (const label of [
    "执行记录 · JSONL",
    "对话内容 · Markdown",
    "投递到本机",
    "投递到远端：cloud",
    "Trace upload failed",
    "remote_memory",
  ])
    assert.ok(page.includes(label), label);
  assert.match(page, /type="checkbox" checked=""/);
  assert.match(page, /value="remote_memory"/);
});
