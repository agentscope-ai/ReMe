import assert from "node:assert/strict";
import test from "node:test";
import { readdirSync, readFileSync } from "node:fs";
import { randomUUID } from "../src/uuid.ts";

const V4 =
  /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

test("randomUUID works without a secure context", () => {
  const original = globalThis.crypto.randomUUID;
  Object.defineProperty(globalThis.crypto, "randomUUID", {
    value: undefined,
    configurable: true,
    writable: true,
  });
  try {
    const first = randomUUID();
    assert.match(first, V4);
    assert.notEqual(first, randomUUID());
  } finally {
    Object.defineProperty(globalThis.crypto, "randomUUID", {
      value: original,
      configurable: true,
      writable: true,
    });
  }
});

test("randomUUID prefers the native implementation", () => {
  assert.match(randomUUID(), V4);
});

test("browser code never calls crypto.randomUUID directly", () => {
  const roots = ["../src", "../../workbench/src"];
  const offenders: string[] = [];
  const visit = (directory: URL) => {
    for (const entry of readdirSync(directory, { withFileTypes: true })) {
      const url = new URL(
        entry.name + (entry.isDirectory() ? "/" : ""),
        directory,
      );
      if (entry.isDirectory()) visit(url);
      else if (/\.tsx?$/.test(entry.name) && entry.name !== "uuid.ts")
        if (/crypto\.randomUUID\(/.test(readFileSync(url, "utf8")))
          offenders.push(entry.name);
    }
  };
  for (const root of roots) visit(new URL(root + "/", import.meta.url));
  assert.deepEqual(offenders, []);
});
