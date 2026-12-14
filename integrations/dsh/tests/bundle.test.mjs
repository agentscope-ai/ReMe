import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import test from "node:test";
import vm from "node:vm";
import semver from "semver";

/** The four DSH packages a host install must provide, in manifest order. */
const DSH_PEERS = [
  "@deepseek-ai/dsh-client-ui-primitives",
  "@deepseek-ai/dsh-llm",
  "@deepseek-ai/dsh-tools",
  "@deepseek-ai/dsh-typert-protocol",
];

/**
 * Which DSH releases each peer range admits, under the two readings that matter.
 *
 * DSH never asks npm whether a plugin may load. `@deepseek-ai/dsh-app-boot`
 * (`0.3.0-rc.2`, `src/plugin-compatibility.ts`) decides: `unmetRequirements()`
 * reads `engines.dsh` when the manifest declares it and otherwise checks every
 * `@deepseek-ai/dsh` / `@deepseek-ai/dsh-*` peer, and `satisfies()` tests those
 * ranges with `semver.satisfies(version, range, { includePrerelease: true })`.
 *
 * That flag is why the table has two answer columns. npm's default reading only
 * lets a prerelease through when some comparator shares its major.minor.patch,
 * so `0.2.1-alpha.1` misses `^0.2.1-alpha.2` and npm calls it unsatisfied — yet
 * the Host admits it, because it already sits inside `>=0.2.0-rc.2 <0.3.0-0`.
 * The same split covers `0.2.2-alpha.1`, `0.2.3-alpha.2` and `0.3.1-alpha.1`.
 * Those older differences are pre-existing behaviour, not something this patch
 * introduced; they are pinned here so a range edit cannot change them silently.
 *
 * Mathematical admission is not a promise of support: only the entries this
 * package actually ran against are described as verified in the README.
 */
const DSH_ADMISSION = [
  // version,        npm default, Host (includePrerelease)
  ["0.1.6", false, false],
  ["0.1.7-rc.1", false, false],
  ["0.1.7-rc.2", true, true],
  ["0.2.0-rc.1", false, false],
  ["0.2.0-rc.2", true, true],
  ["0.2.1-alpha.1", false, true],
  ["0.2.1-alpha.2", true, true],
  ["0.2.1-alpha.4", true, true],
  ["0.2.1-rc.2", true, true],
  ["0.2.2-alpha.1", false, true],
  ["0.2.2-alpha.2", true, true],
  ["0.2.3-alpha.2", false, true],
  ["0.3.0-alpha.1", false, false],
  ["0.3.0-rc.1", false, false],
  ["0.3.0-rc.2", true, true],
  ["0.3.0", true, true],
  ["0.3.1-alpha.1", false, true],
  ["0.4.0-alpha.1", false, false],
  ["0.4.0", false, false],
];

test("declares one installable DeepSeek Harness plugin", async () => {
  const manifest = JSON.parse(
    await readFile(new URL("../package.json", import.meta.url), "utf8"),
  );
  const patch = await readFile(
    new URL("../cordis.patch.yml", import.meta.url),
    "utf8",
  );
  assert.equal(manifest.name, "@agentscope-ai/reme-dsh-plugin");
  assert.equal(manifest.exports["."].import, "./dist/index.js");
  assert.equal(manifest.exports["./client"].default, "./dist/client.js");
  assert.equal(manifest.dsh.client.platform, "web");
  assert.equal(manifest.dsh.bundle.patch, "./cordis.patch.yml");
  assert.equal(manifest.dependencies, undefined);
  for (const dependency of DSH_PEERS) {
    assert.equal(manifest.peerDependenciesMeta[dependency]?.optional, true);
  }
  assert.equal(manifest.peerDependencies.openclaw, undefined);
  // The framework ranges track the same releases as the DSH packages, so a
  // supported DSH install cannot pull a framework the plugin rejects.
  for (const [dependency, supported, rejected] of [
    [
      "@deepseek-ai/cordis",
      ["4.0.4", "4.0.5-alpha.1", "4.0.5", "4.0.6-alpha.1", "4.1.0", "4.2.0"],
      ["4.0.3", "5.0.0"],
    ],
    [
      "@deepseek-ai/schemastery",
      ["3.18.4", "3.18.5-alpha.1", "3.18.5", "3.18.6-alpha.1", "3.20.0"],
      ["3.18.3", "4.0.0"],
    ],
  ]) {
    for (const version of supported)
      assert.ok(
        semver.satisfies(version, manifest.peerDependencies[dependency]),
        `${dependency} ${version} should be supported`,
      );
    for (const version of rejected)
      assert.equal(
        semver.satisfies(version, manifest.peerDependencies[dependency]),
        false,
        `${dependency} ${version} should be rejected`,
      );
  }
  assert.match(patch, /remeMemory: true/);
  assert.match(patch, /id: reme-memory-scope[\s\S]*id: reme-memory\r?\n/);
  assert.doesNotMatch(patch, /id: reme-memory-runtime/);
  assert.doesNotMatch(patch, /@agentscope-ai\/reme\/dsh/);
  assert.equal(patch.match(/@agentscope-ai\/reme-dsh-plugin/g)?.length, 1);
  assert.doesNotMatch(patch, /reme-memory-client/);
});

/**
 * Contract 1 of 2: the releases DSH 0.3.0-rc.2's gate actually admits.
 *
 * This is the reading that decides whether the plugin mounts, and it is the one
 * the `|| ^0.3.0-rc.2` branch was added for. `0.3.0-rc.2` and `0.3.0` must pass;
 * `0.3.0-rc.1` and `0.4.0` must not, so widening either edge of that branch
 * fails here rather than at a user's install. Removing the branch altogether
 * fails on the first row that only the new range admits.
 *
 * These assertions pin SemVer admission only. They do not install anything
 * against a real Host, and they are not evidence that a release works.
 */
test("admits exactly the DSH releases the host gate admits", async () => {
  const manifest = JSON.parse(
    await readFile(new URL("../package.json", import.meta.url), "utf8"),
  );
  for (const dependency of DSH_PEERS) {
    const range = manifest.peerDependencies[dependency];
    for (const [version, , host] of DSH_ADMISSION) {
      assert.equal(
        semver.satisfies(version, range, { includePrerelease: true }),
        host,
        `${dependency} ${version} should be ${host ? "admitted" : "refused"} by the host gate`,
      );
    }
  }
});

/**
 * Contract 2 of 2: what plain `npm install` and `npm view` report for the same
 * ranges.
 *
 * Deliberately narrower than contract 1. Both readings are written down so the
 * difference stays visible instead of looking like an inconsistency: npm calls
 * `0.2.1-alpha.1`, `0.2.2-alpha.1`, `0.2.3-alpha.2` and `0.3.1-alpha.1`
 * unsatisfied while the Host admits them, and it agrees with the Host on every
 * release-version boundary that matters (`0.3.0-rc.2`, `0.3.0`, `0.4.0`).
 */
test("reports the narrower npm reading for the same ranges", async () => {
  const manifest = JSON.parse(
    await readFile(new URL("../package.json", import.meta.url), "utf8"),
  );
  for (const dependency of DSH_PEERS) {
    const range = manifest.peerDependencies[dependency];
    for (const [version, npmDefault] of DSH_ADMISSION) {
      assert.equal(
        semver.satisfies(version, range),
        npmDefault,
        `${dependency} ${version} should be ${npmDefault ? "satisfied" : "unsatisfied"} for npm`,
      );
    }
  }
});

test("builds a lazy DSH browser module for the ReMe settings card", async () => {
  const bundle = await readFile(
    new URL("../dist/client.js", import.meta.url),
    "utf8",
  );
  const statusPage = await readFile(
    new URL("../src/client/status-page.tsx", import.meta.url),
    "utf8",
  );
  assert.match(bundle, /window\.__ModuleLoader__\.load/);
  assert.match(bundle, /id: "@agentscope-ai\/reme-dsh-plugin"/);
  assert.match(bundle, /plugins\.row\.config/);
  assert.match(bundle, /reme-status/);
  assert.match(bundle, /Personal Knowledge Base/);
  assert.match(statusPage, /个人知识库/);
  assert.match(bundle, /health_check/);
  // The settings card stages its drafts with DSH's own form model, shipped by
  // the primitives package this bundle keeps external.
  assert.match(
    bundle,
    /require\("@deepseek-ai\/dsh-client-ui-primitives"\)/,
    "the client bundle resolves the primitives package at runtime",
  );
  assert.match(bundle, /SettingsFormModel/);
});

test("registers configuration on the ReMe bundle row", async () => {
  const bundle = await readFile(
    new URL("../dist/client.js", import.meta.url),
    "utf8",
  );
  let module;
  const document = {
    head: { appendChild() {} },
    createElement() {
      return { dataset: {}, remove() {} };
    },
  };
  vm.runInNewContext(bundle, {
    document,
    window: {
      __ModuleLoader__: {
        load(value) {
          module = value;
        },
      },
    },
  });
  const nodeRequire = createRequire(import.meta.url);
  const client = module.factory((name) =>
    name === "@deepseek-ai/dsh-client-ui-primitives" ? {} : nodeRequire(name),
  );
  const registrations = [];
  const ctx = {
    locale: {
      bind() {
        return (key) => (key === "title" ? "ReMe Memory" : key);
      },
      register() {
        return () => {};
      },
    },
    configForms: {
      get() {
        return {};
      },
      whileServed(_namespaces, register) {
        return register();
      },
    },
    slots: {
      inject(_name, register) {
        return register();
      },
      register(options) {
        registrations.push(options);
        return () => {};
      },
    },
    get() {
      return { rpc: {} };
    },
    effect(execute) {
      return execute();
    },
  };
  client.apply(ctx);
  const item = registrations.find(
    (options) => options.name === "plugins.row.config",
  );
  assert.equal(item.key, "@agentscope-ai/reme-dsh-plugin#reme-memory");
  assert.equal(item.label(), "ReMe Memory");
});
