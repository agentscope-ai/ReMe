import assert from "node:assert/strict";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

test("file search renders one source and highlights only its matched original lines", async (t) => {
  const server = await createServer({
    root: fileURLToPath(new URL("../../", import.meta.url)),
    configFile: false,
    esbuild: { jsx: "automatic" },
    server: { middlewareMode: true, hmr: false },
    appType: "custom",
  });
  t.after(() => server.close());
  const { SearchFileResult } = await server.ssrLoadModule(
    "/workbench/src/knowledge/index.tsx",
  );
  const html = renderToStaticMarkup(
    createElement(SearchFileResult, {
      hit: {
        path: "remefs://daily/n.md",
        version: "v1",
        score: 1,
        coverage: 2,
        truncated: true,
        passages: [
          {
            start_line: 8,
            end_line: 10,
            matched_lines: [9, 10],
            content: "before\nSQLite\nrollback\n",
          },
          {
            start_line: 40,
            end_line: 40,
            matched_lines: [40],
            content: "<source>",
          },
        ],
      },
      name: "daily/n.md",
      selected: true,
      partialLabel: "Partial",
      onOpen() {},
    }),
  );
  assert.equal((html.match(/<button/g) ?? []).length, 1);
  assert.equal((html.match(/<pre>/g) ?? []).length, 2);
  assert.deepEqual(
    [...html.matchAll(/<mark>(.*?)<\/mark>/g)].map((match) => match[1]),
    ["SQLite", "rollback", "&lt;source&gt;"],
  );
  assert.match(html, /<small>40<\/small>/);
  assert.match(html, /Partial/);
});
