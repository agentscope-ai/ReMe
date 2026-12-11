import { useMobileBack, useEditorBack } from "./mobile/back-layers.tsx";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import {
  BrainCircuit,
  ChevronDown,
  ChevronRight,
  Cpu,
  FolderOpen,
  Globe2,
  Plug,
  RotateCw,
} from "lucide-react";
import {
  agentPreset,
  agentPresets,
  cliValue,
  desktopDefaultWorkspace,
  desktopSetupModelFields,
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
import ContextMenu from "./context-menu.tsx";
import { useHost } from "./host.ts";
import TextField from "./backend-field.tsx";
import SettingsCard from "./settings/card.tsx";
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
  onBusyChange,
}: {
  language: Language;
  active: boolean;
  setupLaunch?: LaunchConfig;
  registerGuard?: (guard: NavigationGuard | null) => void;
  section?: BackendSettingsSection;
  speechPreferences?: (disabled: boolean) => ReactNode;
  clientInfo: StudioState["clientInfo"];
  onBusyChange?: (busy: boolean) => void;
}) {
  const t = translator(language);
  const { desktop } = useHost();
  const { request, endpoint, setLaunch: publishLaunch } = useBackendRequest();
  const [launch, setLaunch] = useState(setupLaunch);
  const setup = launch?.answer.cli_args.config === "setup";
  const modelSettings = !setup && section === "model";
  const desktopSetup = Boolean(
    setup && setupLaunch && launch?.metadata.desktop_owned,
  );
  const defaults = launch && initialDraft(launch.answer);
  const [draft, setDraft] = useState<LaunchInput | undefined>(() => defaults);
  const [secretEdits, setSecretEdits] = useState<Record<string, string>>({});
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const [advanced, setAdvanced] = useState<string>();
  const [harnessMenu, setHarnessMenu] = useState<HTMLButtonElement>();
  const harnessLabel = useId();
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
    onBusyChange?.(busy);
    return () => onBusyChange?.(false);
  }, [busy, onBusyChange]);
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
        publishLaunch(next);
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
      const input = desktopSetup
        ? withCliValue(draft, "language", language)
        : draft;
      if (
        desktopSetup &&
        !String(cliValue(input, "workspace_dir") ?? "").trim()
      )
        throw Error(t("backendWorkspaceRequired"));
      const settings = { ...input, env: { ...input.env, ...secretEdits } };
      if (advanced !== undefined) {
        const parsed: unknown = JSON.parse(advanced);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed))
          throw Error(t("backendInvalidArgs"));
        settings.cli_args = parsed as Record<string, unknown>;
      }
      const current = desktopSetup
        ? await request<LaunchConfig>({
            type: "backend",
            action: "get_launch_config",
          })
        : launch;
      const reply = await request<{
        answer: { host: string; port: number; run_id: string };
      }>({
        type: "backend",
        action: "restart_service",
        runId: current.metadata.run_id,
        settings,
      });
      const address = replacementEndpoint(
        endpoint,
        current.metadata.listener,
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
      className="subtle backend-field-reset"
      aria-label={label + " · " + t("backendDefault")}
      onClick={clear}
    >
      {t("backendDefault")}
    </button>
  );
  const fieldLabels = {
    LLM_BASE_URL: t("backendModelUrl"),
    REME_MODEL_NAME: t("backendModelName"),
    LLM_API_KEY: t("backendModelKey"),
    REME_MODEL_EFFORT: t("backendModelEffort"),
    DASHSCOPE_API_KEY: t("backendDashscopeKey"),
  };
  const fieldLabel = (name: string) =>
    fieldLabels[name as keyof typeof fieldLabels] ?? name;
  const resetEnv = (name: string) =>
    (draft.env[name] !== undefined || secretEdits[name] !== undefined) &&
    reset(fieldLabel(name), () => {
      editSecret(name, "");
      change(withEnvValue(draft, name));
    });
  const envInput = (name: string, label = fieldLabel(name)) => {
    const field = envFields[name];
    if (!field) return null;
    const override = draft.env[name];
    const secret = field.type === "secret";
    const configured = override !== undefined || field.default_set;
    const value = secret
      ? (secretEdits[name] ?? "")
      : String(override ?? field.default_value ?? "");
    return (
      <div key={name} className="backend-env-field" data-field={name}>
        <TextField
          label={label}
          required={
            desktopSetup || (setup && setupModelFields(draft).includes(name))
          }
          type={secret ? "password" : field.type === "url" ? "url" : "text"}
          value={value}
          showOptional={!modelSettings}
          actions={modelSettings ? resetEnv(name) : undefined}
          placeholder={
            modelSettings && !secret ? t("backendDefault") : undefined
          }
          configured={
            secret
              ? configured
              : desktopSetup &&
                override === undefined &&
                field.default_set &&
                field.default_value == null
          }
          language={language}
          hint={
            desktopSetup
              ? undefined
              : secret
                ? secretEdits[name]
                  ? t("backendModelKeyReplacement")
                  : configured
                    ? t("savedSecretHint")
                    : t("backendModelKeyHint")
                : undefined
          }
          onChange={(value) =>
            secret
              ? editSecret(name, value)
              : change(withEnvValue(draft, name, value || undefined))
          }
        />
        {!desktopSetup && !modelSettings && resetEnv(name)}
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
  const harnessField = (
    <div className="backend-field">
      {!modelSettings && <span id={harnessLabel}>{t("backendHarness")}</span>}
      <button
        className="backend-select"
        type="button"
        aria-labelledby={harnessLabel + " " + harnessLabel + "-value"}
        aria-haspopup="menu"
        aria-expanded={Boolean(harnessMenu)}
        onClick={(event) => setHarnessMenu(event.currentTarget)}
        onKeyDown={(event) => {
          if (["ArrowDown", "ArrowUp"].includes(event.key)) {
            event.preventDefault();
            setHarnessMenu(event.currentTarget);
          }
        }}
      >
        <span id={harnessLabel + "-value"}>
          {preset?.label ?? t("backendCustomHarness")}
        </span>
        <ChevronDown size={15} aria-hidden />
      </button>
      {harnessMenu && (
        <ContextMenu
          anchor={harnessMenu}
          size={{ width: harnessMenu.offsetWidth, height: 140 }}
          choiceLabel={t("backendHarness")}
          onClose={() => setHarnessMenu(undefined)}
          items={agentPresets.map((option) => ({
            id: option.config,
            label: option.label,
            checked: option === preset,
            select: () => change(withAgentPreset(draft, option)),
          }))}
        />
      )}
    </div>
  );
  const chooseWorkspace = async () => {
    try {
      const path = await desktop?.chooseWorkspace();
      if (path) change(withCliValue(draft, "workspace_dir", path));
    } catch (reason) {
      setError(reason);
    }
  };
  const workspaceValue = String(effective("workspace_dir") ?? "");
  const workspaceField = (
    <div className="backend-workspace-field">
      <TextField
        label={t("backendWorkspace")}
        language={language}
        required={desktopSetup}
        showOptional={setup}
        value={workspaceValue}
        actions={
          !setup &&
          !(desktop && launch.metadata.desktop_owned) &&
          effective("workspace_dir") !== undefined
            ? reset(t("backendWorkspace"), () =>
                change(withCliValue(draft, "workspace_dir")),
              )
            : undefined
        }
        placeholder={
          desktopSetup
            ? undefined
            : (clientInfo?.workspace_dir ?? t("backendInherited"))
        }
        onChange={(value) =>
          change(
            withCliValue(
              draft,
              "workspace_dir",
              desktopSetup ? value : value || undefined,
            ),
          )
        }
      />
      {desktop && launch.metadata.desktop_owned ? (
        <div className="backend-workspace-actions">
          <button
            type="button"
            className="secondary"
            onClick={() => void chooseWorkspace()}
          >
            {t("chooseWorkspaceFolder")}
          </button>
          <button
            type="button"
            className="secondary"
            title={desktopDefaultWorkspace}
            disabled={workspaceValue === desktopDefaultWorkspace}
            onClick={() =>
              change(
                withCliValue(draft, "workspace_dir", desktopDefaultWorkspace),
              )
            }
          >
            {t("useDefaultWorkspace")}
          </button>
        </div>
      ) : (
        setup &&
        effective("workspace_dir") !== undefined &&
        reset(t("backendWorkspace"), () =>
          change(withCliValue(draft, "workspace_dir")),
        )
      )}
    </div>
  );
  const regionFields = (["timezone", "language"] as const).map((path, i) => {
    const label = t((["backendTimezone", "backendLanguage"] as const)[i]);
    const clear = () => change(withCliValue(draft, path));
    const resetField =
      cliValue(draft, path) !== undefined && reset(label, clear);
    return (
      <div key={path} className="backend-env-field">
        <TextField
          label={label}
          language={language}
          showOptional={setup}
          value={String(effective(path) ?? "")}
          actions={!setup ? resetField : undefined}
          placeholder={String(
            (path === "timezone" ? clientInfo?.timezone : undefined) ??
              t("backendInherited"),
          )}
          onChange={(value) =>
            change(withCliValue(draft, path, value || undefined))
          }
        />
        {setup && resetField}
      </div>
    );
  });
  const desktopFields = desktopSetup && (
    <div className="backend-local-fields">
      <section>
        <h2>{t("backendWorkspaceGroup")}</h2>
        {harnessField}
        {workspaceField}
      </section>
      <section>
        <h2>{t("backendModelGroup")}</h2>
        {desktopSetupModelFields.map((name) => envInput(name))}
      </section>
    </div>
  );
  return (
    <div
      className="backend-settings"
      data-local-setup={desktopSetup || undefined}
    >
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void submit();
        }}
      >
        <fieldset
          disabled={busy}
          className={`backend-section${!setup ? " backend-editor" : ""}`}
        >
          {desktopFields}
          {modelSettings && (
            <>
              <SettingsCard
                icon={Cpu}
                title={t("backendHarness")}
                description={t("backendHarnessHint")}
                headingId={harnessLabel}
                className="settings-inline-card backend-inline-card"
              >
                {harnessField}
              </SettingsCard>
              <SettingsCard
                icon={Plug}
                title={t("backendModelService")}
                description={t("backendModelServiceHint")}
              >
                <div className="settings-card-fields backend-model-fields">
                  {desktopSetupModelFields.map((name) => envInput(name))}
                </div>
              </SettingsCard>
              {envFields.REME_MODEL_EFFORT && (
                <SettingsCard
                  icon={BrainCircuit}
                  title={t("backendModelReasoning")}
                  description={t("backendModelReasoningHint")}
                  className="settings-inline-card backend-inline-card"
                >
                  {envInput("REME_MODEL_EFFORT")}
                </SettingsCard>
              )}
            </>
          )}
          {!desktopSetup && setup && harnessField}
          {!desktopSetup &&
            (setup || section === "workspace") &&
            (setup ? (
              <>
                {workspaceField}
                {regionFields}
              </>
            ) : (
              <>
                <SettingsCard
                  icon={FolderOpen}
                  title={t("backendWorkspaceGroup")}
                  description={t("backendWorkspaceHint")}
                >
                  <div className="settings-card-fields">{workspaceField}</div>
                </SettingsCard>
                <SettingsCard
                  icon={Globe2}
                  title={t("backendRegionGroup")}
                  description={t("backendRegionHint")}
                >
                  <div className="settings-card-fields" data-columns="2">
                    {regionFields}
                  </div>
                </SettingsCard>
              </>
            ))}
          {!desktopSetup &&
            setup &&
            Object.keys(envFields).map((name) => envInput(name))}
          {!setup && section === "speech" && (
            <SpeechServiceSettings
              language={language}
              config={speech}
              draft={speech}
              apiKey={secretEdits.DASHSCOPE_API_KEY ?? ""}
              apiKeyAction={resetEnv("DASHSCOPE_API_KEY")}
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
          )}
          {!desktopSetup &&
            (setup ||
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
          {busy && setup && <p role="status">{t("backendRestarting")}</p>}
          <footer className={!setup ? "backend-editor-footer" : undefined}>
            {!setup && (
              <p className="settings-note">
                {t(
                  launch.metadata.desktop_owned
                    ? "backendDesktopStorageHint"
                    : "backendSessionStorageHint",
                )}
              </p>
            )}
            <button type="submit" className="primary">
              {!setup && <RotateCw size={15} aria-hidden />}
              {t(
                busy && !setup
                  ? "backendRestarting"
                  : desktopSetup
                    ? "backendStartLocal"
                    : setup
                      ? "backendFinishSetup"
                      : dirty
                        ? "backendApply"
                        : "backendRestart",
              )}
            </button>
          </footer>
        </fieldset>
      </form>
      {!setup && section === "speech" && speechPreferences?.(busy)}
    </div>
  );
}
