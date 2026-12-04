import { useMobileBack, useEditorBack } from "./mobile/back-layers.tsx";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { ChevronRight } from "lucide-react";
import {
  agentPreset,
  agentPresets,
  cliValue,
  replacementEndpoint,
  speechPaths,
  setupModelFields,
  withAgentPreset,
  withCliValue,
  withEnvValue,
  type LaunchConfig,
  type LaunchInput,
  type NavigationGuard,
} from "../../client/src/backend.ts";
import type { StudioState } from "../../client/src/protocol.ts";
import { errorText, translator, type Language } from "../../client/src/i18n.ts";
import { useBackendRequest } from "./backend-access.tsx";
import { useDesktopEditor } from "./desktop-navigation.tsx";
import TextField from "./backend-field.tsx";
import SpeechServiceSettings from "./speech/service-settings.tsx";
import "./backend-settings.css";

export type BackendSettingsSection = "workspace" | "model" | "speech";

function initialDraft(input: LaunchInput) {
  return input.cli_args.config === "setup"
    ? withCliValue(input, "config", "proactive")
    : input;
}

export default function BackendSettingsPanel({
  language,
  active,
  setupLaunch,
  registerGuard,
  section = "workspace",
  speechPreferences,
  clientInfo,
}: {
  language: Language;
  active: boolean;
  setupLaunch?: LaunchConfig;
  registerGuard?: (guard: NavigationGuard | null) => void;
  section?: BackendSettingsSection;
  speechPreferences?: (disabled: boolean) => ReactNode;
  clientInfo: StudioState["clientInfo"];
}) {
  const t = translator(language);
  const { request, endpoint, setLaunch: publishLaunch } = useBackendRequest();
  const [launch, setLaunch] = useState(setupLaunch);
  const setup = launch?.answer.cli_args.config === "setup";
  const defaults = launch && initialDraft(launch.answer);
  const [draft, setDraft] = useState<LaunchInput | undefined>(() => defaults);
  const [secretEdits, setSecretEdits] = useState<Record<string, string>>({});
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const [advanced, setAdvanced] = useState<string>();
  const mounted = useRef(false);
  const dirty =
    advanced !== undefined ||
    Object.keys(secretEdits).length > 0 ||
    JSON.stringify(draft) !== JSON.stringify(defaults);
  const mobileBack = useMobileBack();
  const discardDraft = () => {
    setAdvanced(undefined);
    setSecretEdits({});
    setDraft(defaults);
    setError(undefined);
  };
  useDesktopEditor("settings", active && !setupLaunch && (dirty || busy), {
    dirty,
    saving: busy,
    leave: discardDraft,
  });
  useEditorBack(active && (busy || dirty), dirty, busy, () => {
    discardDraft();
    if (!setupLaunch) mobileBack?.leave();
  });
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  useEffect(() => {
    if (!active || setupLaunch) return;
    let live = true;
    setError(undefined);
    request<LaunchConfig>({ type: "backend", action: "get_launch_config" })
      .then((next) => {
        if (!live) return;
        setLaunch(next);
        setDraft(initialDraft(next.answer));
        setSecretEdits({});
        setAdvanced(undefined);
      })
      .catch((reason) => {
        if (live) setError(reason);
      });
    return () => {
      live = false;
    };
  }, [active, endpoint, setupLaunch]);
  useEffect(() => {
    if (!active || !dirty || busy) return;
    if (mobileBack) registerGuard?.((next) => mobileBack.confirm(next));
    const unload = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", unload);
    return () => {
      if (mobileBack) registerGuard?.(null);
      window.removeEventListener("beforeunload", unload);
    };
  }, [active, dirty, busy, registerGuard, mobileBack]);

  if (!launch || !draft)
    return (
      <p role="status">
        {error ? errorText(error, language) : t("backendLoading")}
      </p>
    );

  const { env_fields: envFields } = launch.metadata;
  function change(next: LaunchInput) {
    setDraft(next);
    setAdvanced(undefined);
    setError(undefined);
  }
  function editSecret(name: string, value: string) {
    setSecretEdits((previous) => {
      const next = { ...previous };
      if (value) next[name] = value;
      else delete next[name];
      return next;
    });
    setError(undefined);
  }
  const submit = async () => {
    if (!launch || !draft || busy) return;
    setBusy(true);
    setError(undefined);
    try {
      const settings = { ...draft, env: { ...draft.env, ...secretEdits } };
      if (advanced !== undefined) {
        const parsed: unknown = JSON.parse(advanced);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed))
          throw Error(t("backendInvalidArgs"));
        settings.cli_args = parsed as Record<string, unknown>;
      }
      const reply = await request<{
        answer: { host: string; port: number; run_id: string };
      }>({
        type: "backend",
        action: "restart_service",
        runId: launch.metadata.run_id,
        settings,
      });
      const address = replacementEndpoint(
        endpoint,
        launch.metadata.listener,
        reply.answer,
      );
      const previousOrigin = new URL(endpoint).origin;
      const moved = address.origin !== previousOrigin;
      const sameSite = window.location.origin === previousOrigin;
      const deadline = Date.now() + 120_000;
      while (mounted.current && Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 700));
        if (!mounted.current) return;
        try {
          const ready = await request<boolean>({
            type: "backend",
            action: "health_check",
            endpoint: address.href,
            runId: reply.answer.run_id,
            followReplacement: moved && !sameSite,
          });
          if (!ready) continue;
        } catch {
          continue;
        }
        if (!mounted.current) return;
        if (moved) {
          if (sameSite) {
            const target = new URL(window.location.href);
            target.host = address.host;
            window.location.assign(target.href);
          }
        } else {
          const next = await request<LaunchConfig>({
            type: "backend",
            action: "get_launch_config",
          });
          setLaunch(next);
          setDraft(next.answer);
          setSecretEdits({});
          setAdvanced(undefined);
          publishLaunch(next);
        }
        return;
      }
      if (mounted.current) throw Error(t("backendRestartTimeout"));
    } catch (reason) {
      if (mounted.current) setError(reason);
    } finally {
      if (mounted.current) setBusy(false);
    }
  };

  const reset = (label: string, clear: () => void) => (
    <button
      type="button"
      className="subtle"
      aria-label={label + " · " + t("backendDefault")}
      onClick={clear}
    >
      {t("backendDefault")}
    </button>
  );
  const resetEnv = (name: string) =>
    (draft.env[name] !== undefined || secretEdits[name] !== undefined) &&
    reset(name, () => {
      editSecret(name, "");
      change(withEnvValue(draft, name));
    });
  const envInput = (name: string) => {
    const field = envFields[name];
    const override = draft.env[name];
    const secret = field.type === "secret";
    const value = secret
      ? (secretEdits[name] ?? "")
      : String(override ?? field.default_value ?? "");
    return (
      <div key={name}>
        <TextField
          label={name}
          required={setup && setupModelFields(draft).includes(name)}
          type={secret ? "password" : field.type === "url" ? "url" : "text"}
          value={value}
          configured={secret && (override !== undefined || field.default_set)}
          language={language}
          hint={
            override !== undefined || secretEdits[name] !== undefined
              ? t("backendOverride")
              : field.source === "override"
                ? undefined
                : (field.source ?? undefined)
          }
          onChange={(value) =>
            secret
              ? editSecret(name, value)
              : change(withEnvValue(draft, name, value || undefined))
          }
        />
        {resetEnv(name)}
      </div>
    );
  };
  const paths = speechPaths(draft);
  const preset = agentPreset(draft);
  const effective = (path: string) => cliValue(draft, path);
  const speechValue = (field: keyof typeof paths) =>
    paths[field].map(effective).find((v) => v !== undefined && v !== null);
  const speech = {
    asr_enabled: Boolean(speechValue("asr_enabled") ?? clientInfo?.asr),
    tts_enabled: Boolean(speechValue("tts_enabled") ?? clientInfo?.tts),
    asr_model: String(speechValue("asr_model") ?? ""),
    tts_model: String(speechValue("tts_model") ?? ""),
    speech_base_url: String(speechValue("speech_base_url") ?? ""),
    tts_voice: String(speechValue("tts_voice") ?? ""),
    asr_available: paths.asr_enabled.length > 0,
    tts_available: paths.tts_enabled.length > 0,
    dashscope_api_key_set:
      draft.env.DASHSCOPE_API_KEY !== undefined ||
      envFields.DASHSCOPE_API_KEY?.default_set ||
      false,
  };
  return (
    <div className="backend-settings">
      {section === "speech" && speechPreferences?.(busy)}
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void submit();
        }}
      >
        <fieldset disabled={busy} className="backend-section">
          {(setup || section === "workspace" || section === "model") && (
            <label className="backend-field">
              <span>{t("backendHarness")}</span>
              <select
                value={preset?.config ?? ""}
                onChange={(event) => {
                  const selected = agentPresets.find(
                    ({ config }) => config === event.target.value,
                  );
                  if (selected) change(withAgentPreset(draft, selected));
                }}
              >
                {!preset && (
                  <option value="" disabled>
                    {t("backendCustomHarness")}
                  </option>
                )}
                {agentPresets.map(({ config, label }) => (
                  <option key={config} value={config}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
          )}
          {(setup || section === "workspace") && (
            <>
              {(["workspace_dir", "timezone", "language"] as const).map(
                (path, i) => (
                  <div key={path}>
                    <TextField
                      label={t(
                        (
                          [
                            "backendWorkspace",
                            "backendTimezone",
                            "backendLanguage",
                          ] as const
                        )[i],
                      )}
                      language={language}
                      value={String(effective(path) ?? "")}
                      placeholder={String(
                        (path === "workspace_dir" || path === "timezone"
                          ? clientInfo?.[path]
                          : undefined) ?? t("backendInherited"),
                      )}
                      onChange={(v) =>
                        change(withCliValue(draft, path, v || undefined))
                      }
                    />
                    {cliValue(draft, path) !== undefined &&
                      reset(path, () => change(withCliValue(draft, path)))}
                  </div>
                ),
              )}
            </>
          )}
          {(setup || section === "model") &&
            Object.keys(envFields)
              .filter((name) => name !== "DASHSCOPE_API_KEY" || setup)
              .map(envInput)}
          {!setup && section === "speech" && (
            <>
              <SpeechServiceSettings
                language={language}
                config={speech}
                draft={speech}
                apiKey={secretEdits.DASHSCOPE_API_KEY ?? ""}
                onKeyChange={(value) => editSecret("DASHSCOPE_API_KEY", value)}
                onChange={(field, v) =>
                  change(
                    paths[field].reduce(
                      (result, path) =>
                        withCliValue(result, path, v === "" ? undefined : v),
                      draft,
                    ),
                  )
                }
                onReset={() =>
                  change(
                    Object.values(paths)
                      .flat()
                      .reduce(
                        (result, path) => withCliValue(result, path),
                        draft,
                      ),
                  )
                }
              />
              {resetEnv("DASHSCOPE_API_KEY")}
            </>
          )}
          {(setup ||
            section === "workspace" ||
            (section === "speech" &&
              !speech.asr_available &&
              !speech.tts_available)) && (
            <details className="backend-cli">
              <summary>
                <ChevronRight size={15} aria-hidden />
                {t("backendCliArgs")}
              </summary>
              <textarea
                aria-label={t("backendCliArgs")}
                rows={6}
                wrap="off"
                spellCheck={false}
                autoCapitalize="off"
                autoCorrect="off"
                value={advanced ?? JSON.stringify(draft.cli_args, null, 2)}
                onChange={(e) => {
                  const text = e.target.value;
                  setAdvanced(text);
                  try {
                    const cli_args = JSON.parse(text);
                    if (
                      cli_args &&
                      typeof cli_args === "object" &&
                      !Array.isArray(cli_args)
                    )
                      setDraft({ ...draft, cli_args });
                  } catch {
                    /* Allow incomplete JSON while typing. */
                  }
                }}
              />
            </details>
          )}
          {error != null && (
            <p role="alert" className="action-error">
              {errorText(error, language)}
            </p>
          )}
          {busy && <p role="status">{t("backendRestarting")}</p>}
          <p className="settings-note">{t("backendStorageHint")}</p>
          <footer>
            <button type="submit" className="primary">
              {t(
                setup
                  ? "backendFinishSetup"
                  : dirty
                    ? "backendApply"
                    : "backendRestart",
              )}
            </button>
          </footer>
        </fieldset>
      </form>
    </div>
  );
}
