import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { defaultLanguage, format, languages, messages, nextLanguage, validateMessages } from "../../docs/.vitepress/i18n/index.mjs";
import { parameterRows } from "../../docs/.vitepress/theme/tool-parameters.mjs";

test("the site and generators share the two published languages", () => {
  assert.deepEqual(languages, ["zh", "en"]);
  assert.equal(defaultLanguage, "zh");
  assert.equal(nextLanguage("zh"), "en");
  assert.equal(nextLanguage("en"), "zh");
  validateMessages(messages);
});

test("translation errors report the language and the full key", () => {
  const base = { tool: { title: "Hello {name}" } };
  for (const tool of [{}, { title: " " }, { title: false }, { title: "Hello {field}" }]) {
    assert.throws(() => validateMessages({ base, xx: { tool } }), /xx\.tool\.title/);
  }
  assert.throws(() => validateMessages({ base, xx: { ...base, extra: "extra" } }), /xx\.extra/);
  assert.throws(() => validateMessages({ base, xx: { tool: [] } }), /xx\.tool/);
  assert.throws(() => format("{field}", {}), /field/);
  assert.equal(format("{name}", { name: "{other}", other: "value" }), "{other}");
});

test("schema hints follow the sentence order of the selected language", () => {
  const schema = {
    properties: { item: { type: "array", items: { minLength: 2 } } },
    allOf: [{ if: { required: ["filter"] }, then: { required: ["item"] } }],
  };
  const [zh] = parameterRows(schema, messages.zh);
  const [en] = parameterRows(schema, messages.en);
  assert.deepEqual(zh.hints, ["传入 filter 时，必填"]);
  assert.deepEqual(en.hints, ["required when filter is supplied"]);
  assert.deepEqual(zh.limits, ["每项字符数 ≥ 2"]);
  assert.deepEqual(en.limits, ["Each item · Length ≥ 2"]);
});

test("generated panels and Job references use their locale's labels", async () => {
  const read = file => readFile(new URL("../.generated/site/" + file, import.meta.url), "utf8");
  for (const lang of languages) {
    const { common, prompt, jobGroups, jobs } = messages[lang];
    const catalog = JSON.parse(await read(`.vitepress/agents-${lang}.json`));
    for (const { panels } of Object.values(catalog.agents)) {
      for (const [key, panel] of Object.entries(panels)) {
        assert.equal(panel.label, prompt.agentTabs[key]);
      }
    }
    for (const { panels } of Object.values(catalog.tools)) {
      if (!panels.template) continue;
      assert.equal(panels.template.label, prompt.template);
      for (const [key, panel] of Object.entries(panels)) {
        if (key === "description") assert.equal(panel.label, common.description);
        else if (key !== "template") assert.equal(panel.label, prompt.flags[key]);
      }
    }
    const reference = await read(`${lang}/reference/jobs.md`);
    assert.ok(reference.includes("# " + jobs.title));
    for (const group of catalog.toolGroups) {
      assert.equal(group.text, jobGroups[group.id ?? "other"]);
      assert.ok(reference.includes("## " + group.text));
    }
  }
});
