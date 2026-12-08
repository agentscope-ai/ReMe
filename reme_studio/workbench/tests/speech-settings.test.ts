import assert from "node:assert/strict";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import type {
  SpeechCapabilities,
  SpeechValues,
} from "../../client/src/backend.ts";
import type { StudioState } from "../../client/src/protocol.ts";
import { defaultSettings } from "../../client/src/settings.ts";

const config: SpeechCapabilities & SpeechValues = {
  asr_enabled: false,
  tts_enabled: false,
  speech_base_url: "https://speech.example/api/v1",
  asr_model: "recognition-model",
  tts_model: "synthesis-model",
  tts_voice: "voice-1",
  dashscope_api_key_set: true,
  asr_available: true,
  tts_available: true,
};

test("speech settings separate service capabilities from device playback preferences", async (t) => {
  const server = await createServer({
    configFile: false,
    root: fileURLToPath(new URL("../../", import.meta.url)),
    server: { middlewareMode: true, watch: null, hmr: false, ws: false },
  });
  t.after(() => server.close());
  const { default: SpeechServiceSettings } = await server.ssrLoadModule(
    "/workbench/src/speech/service-settings.tsx",
  );
  const { default: VoiceSettings } = await server.ssrLoadModule(
    "/workbench/src/speech/settings.tsx",
  );
  const { HostContext } = await server.ssrLoadModule("/workbench/src/host.ts");
  const service = (
    changes: Partial<SpeechCapabilities & SpeechValues>,
    apiKey = "",
  ) =>
    renderToStaticMarkup(
      createElement(
        "fieldset",
        {},
        createElement(SpeechServiceSettings, {
          language: "zh",
          config: { ...config, ...changes },
          draft: { ...config, ...changes },
          apiKey,
          onKeyChange: () => {},
          onChange: () => {},
          onReset: () => {},
        }),
      ),
    );
  const preferences = (tts: boolean, automatic: boolean, disabled = false) =>
    renderToStaticMarkup(
      createElement(
        HostContext.Provider,
        { value: {} },
        createElement(VoiceSettings, {
          state: {
            settings: {
              ...defaultSettings,
              language: "zh",
              voiceEnabled: automatic,
            },
            speech: { asr: true, tts },
          } as StudioState,
          run: async () => {},
          disabled,
        }),
      ),
    );

  const input = (html: string, value: string) => {
    const tag = html
      .match(/<input\b[^>]*>/g)
      ?.find((tag) => tag.includes(`value="${value}"`));
    assert.ok(tag, `Missing input for ${value}`);
    return tag;
  };

  await t.test(
    "disabled services keep all configuration visible and optional",
    () => {
      const html = service({});
      assert.equal((html.match(/role="switch"/g) ?? []).length, 2);
      for (const value of [
        "recognition-model",
        "synthesis-model",
        "voice-1",
        config.speech_base_url!,
      ])
        assert.doesNotMatch(input(html, value), /required=/);
      assert.match(html, /type="password"/);
      assert.doesNotMatch(html, /<details\b|<summary\b/);
    },
  );
  await t.test(
    "enabled services can inherit their model, voice and URL from the server config",
    () => {
      const html = service({ asr_enabled: true, tts_enabled: true });
      for (const value of [
        "recognition-model",
        "synthesis-model",
        "voice-1",
        config.speech_base_url,
      ]) {
        assert.doesNotMatch(input(html, value), /required=/);
        assert.match(input(html, value), /placeholder="使用配置文件默认值"/);
      }
    },
  );
  await t.test(
    "saved credentials show a placeholder and only new credentials can be revealed",
    () => {
      const html = service({ asr_enabled: true, tts_enabled: true });
      const key = html.match(/<input[^>]*type="password"[^>]*>/)?.[0];
      assert.ok(key);
      assert.match(key, /value=""/);
      assert.doesNotMatch(key, /required=/);
      assert.match(key, /placeholder="\*\*\*"/);
      assert.match(key, /aria-description="已设置，留空以保留"/);
      assert.doesNotMatch(html, /aria-label="显示密钥"/);
      const replacement = service({ asr_enabled: true }, "replacement");
      assert.match(input(replacement, "replacement"), /type="password"/);
      assert.match(replacement, /aria-label="显示密钥"/);
      assert.doesNotMatch(input(html, config.speech_base_url!), /required=/);
      assert.doesNotMatch(html, /<details\b|<summary\b/);
      const missingKey = service({
        asr_enabled: true,
        dashscope_api_key_set: false,
      });
      assert.doesNotMatch(missingKey, /placeholder="\*\*\*"/);
      assert.match(
        missingKey.match(/<input[^>]*type="password"[^>]*>/)![0],
        /required=/,
      );
    },
  );
  await t.test(
    "manual playback volume remains available with automatic narration off",
    () => {
      const html = preferences(true, false);
      const range = html.match(/<input[^>]*type="range"[^>]*>/)?.[0];
      assert.ok(range);
      assert.doesNotMatch(range, /disabled=/);
      for (const label of ["朗读新的对话回复", "朗读主动提醒"]) {
        const control = html
          .match(/<button\b[^>]*>/g)
          ?.find((tag) => tag.includes(`aria-label="${label}"`));
        assert.ok(control);
        assert.match(control, /disabled=/);
      }
      assert.match(html, /手动点击朗读/);
      assert.match(html, /录音方式与快捷键/);
      assert.doesNotMatch(html, /<details\b|<summary\b/);
    },
  );
  await t.test(
    "automatic narration exposes its reply and reminder choices",
    () => {
      const html = preferences(true, true);
      assert.match(html, /朗读新的对话回复/);
      assert.match(html, /朗读主动提醒/);
      assert.equal((html.match(/role="switch"/g) ?? []).length, 4);
    },
  );
  await t.test(
    "unavailable synthesis and backend restarts disable playback changes",
    () => {
      for (const html of [
        preferences(false, false),
        preferences(true, true, true),
      ]) {
        const range = html.match(/<input[^>]*type="range"[^>]*>/)?.[0];
        assert.ok(range);
        assert.match(range, /disabled=/);
      }
      assert.match(preferences(false, false), /语音合成暂不可用/);
    },
  );
});
