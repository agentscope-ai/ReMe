import { useContext, useEffect, useState } from "react";
import {
  Cable,
  FolderOpen,
  Cpu,
  AudioLines,
  Palette,
  Sparkles,
  Bell,
  Info,
  Globe,
  ArrowUpRight,
  Monitor,
  Sun,
  Moon,
  Check,
  Download,
  ChevronRight,
} from "lucide-react";
import type { StudioState, StudioAction } from "../../client/src/protocol.ts";
import { dialogueSources, sleepDurations } from "../../client/src/protocol.ts";
import { errorText, translator } from "../../client/src/i18n.ts";
import { useHost } from "./host.ts";
import ConnectionForm, { connectionOptions } from "./connection-form.tsx";
import { connectionMode } from "../../client/src/settings.ts";
import { Switch } from "./ui.tsx";
import VoiceSettings from "./speech/settings.tsx";
import SplitPane, { SidebarHeading } from "./split-pane.tsx";
import { githubUrl, WorkspaceLayout } from "./workspace-titlebar.tsx";
import BackendSettingsPanel, {
  type BackendSettingsSection,
} from "./backend-settings.tsx";
import type { NavigationGuard } from "../../client/src/backend.ts";
import { useNavigationState } from "./navigation.tsx";

const sections = [
  ["appearance", Palette, "appearanceHint"],
  ["connectionSettings", Cable, "connectionSettingsHint"],
  ["workspaceSettings", FolderOpen, "workspaceSettingsHint"],
  ["modelSettings", Cpu, "modelSettingsHint"],
  ["speechSettings", AudioLines, "speechSettingsHint"],
  ["desktopCompanion", Sparkles, "remyHint"],
  ["notificationSettings", Bell, "notificationSettingsHint"],
  ["about", Info, "aboutHint"],
] as const;

const backendSections: Partial<Record<string, BackendSettingsSection>> = {
  workspaceSettings: "workspace",
  modelSettings: "model",
  speechSettings: "speech",
};

export default function Settings({
  state,
  version,
  companionVisible,
  desktop,
  windowTransparency,
  open,
  navigate = (next) => next(),
  registerGuard,
  collapsed,
  onNavigate,
}: {
  state: StudioState;
  version: string;
  companionVisible: boolean;
  desktop: boolean;
  windowTransparency: boolean;
  open: boolean;
  navigate?: NavigationGuard;
  registerGuard?: (guard: NavigationGuard | null) => void;
  collapsed?: boolean;
  onNavigate?: () => void;
}) {
  const { action, desktop: desktopControls } = useHost();
  const mobile = useContext(WorkspaceLayout)?.mobile;
  const t = translator(state.settings.language);
  const [section, setSection] = useNavigationState<string | null>(
    "settings",
    "section",
    null,
  );
  const [editingConnection, setEditingConnection] = useState(false);
  const [scale, setScale] = useState(state.settings.scale);
  const [error, setError] = useState<unknown>(null);
  const [saving, setSaving] = useState(false);
  useEffect(() => setScale(state.settings.scale), [state.settings.scale]);
  const run = async (value: StudioAction | (() => Promise<void>)) => {
    setError(null);
    setSaving(true);
    try {
      await (typeof value === "function" ? value() : action(value));
      return true;
    } catch (error) {
      setError(error);
      return false;
    } finally {
      setSaving(false);
    }
  };
  const items = sections.filter(([id]) => desktop || id !== "desktopCompanion");
  const current = items.find(([id]) => id === section) ?? items[0];
  const selected = current[0];
  const backendSection = backendSections[selected];
  const mode =
    state.settings.connectionMode ?? connectionMode(state.settings.endpoint);
  const issue =
    error !== null
      ? errorText(error, state.settings.language)
      : state.settingsError && !editingConnection
        ? state.settingsError
        : selected === "connectionSettings" && state.connection !== "connected"
          ? state.connectionError
          : "";
  return (
    <section className="settings-layout" aria-label={t("desktopSettings")}>
      <SplitPane
        name="settings"
        mobileTitle={
          mobile && section
            ? t(selected === "about" ? "versionAndUpdates" : selected)
            : undefined
        }
        onBack={mobile && section ? () => setSection(null) : undefined}
        path={[
          {
            label: t("settings"),
            onSelect: () => navigate(() => setSection(null)),
          },
          {
            label: t(
              mobile && selected === "about" ? "versionAndUpdates" : selected,
            ),
          },
        ]}
        language={state.settings.language}
        collapsed={collapsed}
        sidebar={
          <>
            <SidebarHeading eyebrow="YOUR SPACE" title={t("settings")} />
            <nav className="settings-nav" aria-label={t("desktopSettings")}>
              {items.map(([id, Icon]) => (
                <button
                  key={id}
                  type="button"
                  className="settings-nav-item"
                  aria-current={selected === id ? "page" : undefined}
                  onClick={() => {
                    const next = () => {
                      setSection(id);
                      onNavigate?.();
                    };
                    if (backendSection && backendSections[id]) next();
                    else navigate(next);
                  }}
                >
                  {mobile && id === "about" ? (
                    <Download size={18} aria-hidden />
                  ) : (
                    <Icon size={16} aria-hidden />
                  )}
                  {t(mobile && id === "about" ? "versionAndUpdates" : id)}
                </button>
              ))}
            </nav>
          </>
        }
      >
        {mobile && !section ? (
          <div className="mobile-settings-home">
            {[
              ["appearance", "notificationSettings"],
              [
                "connectionSettings",
                "workspaceSettings",
                "modelSettings",
                "speechSettings",
              ],
              ["about"],
            ].map((group, index) => (
              <section key={index}>
                {index < 2 && (
                  <h2>
                    {state.settings.language === "zh"
                      ? index === 0
                        ? "通用"
                        : "服务"
                      : index === 0
                        ? "General"
                        : "Service"}
                  </h2>
                )}
                {group.map((id) => {
                  const item = items.find(([value]) => value === id)!;
                  const Icon = item[1];
                  return (
                    <button
                      key={id}
                      type="button"
                      className="mobile-setting-link"
                      onClick={() => setSection(id)}
                    >
                      <Icon size={22} aria-hidden />
                      <span>
                        {t(id === "about" ? "versionAndUpdates" : item[0])}
                      </span>
                      <ChevronRight size={17} aria-hidden />
                    </button>
                  );
                })}
              </section>
            ))}
          </div>
        ) : (
          <div className="settings-detail">
            <div className="settings-detail-inner">
              {!mobile && selected !== "about" && (
                <span className="eyebrow">PREFERENCES</span>
              )}
              {!mobile && (
                <h2>
                  {t(
                    mobile && selected === "about"
                      ? "versionAndUpdates"
                      : selected,
                  )}
                </h2>
              )}
              {selected !== "about" && (
                <p className="page-description">{t(current[2])}</p>
              )}
              {issue && (
                <div className="action-error" role="alert">
                  {issue}
                </div>
              )}
              {backendSection && (
                <BackendSettingsPanel
                  clientInfo={state.clientInfo}
                  key={state.settings.endpoint}
                  language={state.settings.language}
                  active={open}
                  registerGuard={registerGuard}
                  section={backendSection}
                  speechPreferences={(disabled) => (
                    <VoiceSettings
                      state={state}
                      run={run}
                      disabled={disabled}
                    />
                  )}
                />
              )}
              {selected === "connectionSettings" && (
                <div className="setting-group">
                  <div className="setting-row">
                    <div>
                      <h3>{t(connectionOptions[mode].label)}</h3>
                      <p className="workspace-path">
                        {state.settings.endpoint}
                      </p>
                    </div>
                    <span className="status-pill">
                      <i
                        className={
                          state.connection === "connected"
                            ? "connection-dot online"
                            : "connection-dot"
                        }
                      />
                      {t(
                        state.connection === "connected"
                          ? "connected"
                          : state.connection === "error"
                            ? "backendNotConnected"
                            : "reconnecting",
                      )}
                    </span>
                    {!editingConnection && (
                      <button
                        className="secondary"
                        onClick={() => setEditingConnection(true)}
                      >
                        {t("changeConnection")}
                      </button>
                    )}
                  </div>
                  {editingConnection && (
                    <ConnectionForm
                      key={state.settings.endpoint}
                      state={state}
                      onClose={() => setEditingConnection(false)}
                    />
                  )}
                  {desktopControls && state.collector && (
                    <>
                      <h3>{t("localDialogueSources")}</h3>
                      <p>
                        {t(
                          state.collector.available
                            ? "localDialogueHint"
                            : "collectorUnavailable",
                        )}
                      </p>
                      {state.collector.phase && (
                        <p role="status">
                          {t(
                            (
                              {
                                starting: "collectorStarting",
                                running: "collectorRunning",
                                retrying: "collectorRetrying",
                              } as const
                            )[state.collector.phase],
                          )}
                        </p>
                      )}
                      {dialogueSources.map((source) => (
                        <div className="setting-row" key={source}>
                          <span>
                            {source === "codex" ? "Codex" : "Claude Code"}
                          </span>
                          <Switch
                            aria-label={
                              source === "codex" ? "Codex" : "Claude Code"
                            }
                            checked={state.collector!.sources.includes(source)}
                            disabled={saving || !state.collector!.available}
                            onCheckedChange={(enabled) =>
                              void run(() =>
                                desktopControls.setDialogueSource(
                                  state.collector!.scope,
                                  source,
                                  enabled,
                                ),
                              )
                            }
                          />
                        </div>
                      ))}
                    </>
                  )}
                  {mobile &&
                    state.connection !== "connected" &&
                    (mode === "local" || mode === "selfHosted") && (
                      <details className="backend-start-command">
                        <summary>{t("backendStartCommand")}</summary>
                        <code>reme start config=proactive</code>
                      </details>
                    )}
                </div>
              )}
              {selected === "appearance" && (
                <>
                  <div className="setting-group">
                    <div className="setting-row">
                      <div>
                        <h3>{t("interfaceLanguage")}</h3>
                        <p>
                          {t("chinese")} / {t("english")}
                        </p>
                      </div>
                      <select
                        aria-label={t("interfaceLanguage")}
                        value={state.settings.language}
                        disabled={saving}
                        onChange={(event) =>
                          void run({
                            type: "settings.update",
                            language: event.target.value as "zh" | "en",
                          })
                        }
                      >
                        <option value="zh">{t("chinese")}</option>
                        <option value="en">{t("english")}</option>
                      </select>
                    </div>
                  </div>
                  <div className="setting-group appearance-group">
                    <h3>{t("theme")}</h3>
                    <div
                      className="theme-options"
                      role="group"
                      aria-label={t("theme")}
                    >
                      {(["light", "dark", "system"] as const).map((theme) => {
                        const Icon =
                          theme === "light"
                            ? Sun
                            : theme === "dark"
                              ? Moon
                              : Monitor;
                        return (
                          <button
                            key={theme}
                            aria-pressed={state.settings.theme === theme}
                            disabled={saving}
                            onClick={() =>
                              void run({ type: "settings.update", theme })
                            }
                          >
                            <div className={`theme-preview ${theme}`}>
                              <div className="mini-sidebar" />
                              <div className="mini-content">
                                <i />
                                <i />
                                <i />
                              </div>
                              {state.settings.theme === theme && (
                                <span>
                                  <Check size={12} />
                                </span>
                              )}
                            </div>
                            <span>
                              <Icon size={14} />
                              {t(
                                theme === "system"
                                  ? "systemTheme"
                                  : theme === "light"
                                    ? "lightTheme"
                                    : "darkTheme",
                              )}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                  {windowTransparency && (
                    <div className="setting-group">
                      <div className="setting-row">
                        <div>
                          <h3>{t("transparentBackground")}</h3>
                          <p>{t("transparentBackgroundHint")}</p>
                        </div>
                        <Switch
                          aria-label={t("transparentBackground")}
                          checked={state.settings.transparentBackground}
                          disabled={saving}
                          onCheckedChange={(transparentBackground) =>
                            void run({
                              type: "settings.update",
                              transparentBackground,
                            })
                          }
                        />
                      </div>
                    </div>
                  )}
                  <p className="settings-note">{t("shortcutHint")}</p>
                </>
              )}
              {selected === "desktopCompanion" && desktopControls && (
                <>
                  <div className="pet-preview">
                    <img src={desktopControls.companionAvatar} alt="Remy" />
                    <span>{t("companionCaption")}</span>
                  </div>
                  <div className="setting-group">
                    <label className="setting-range">
                      <span>
                        {t("characterSize")}
                        <strong>{Math.round(scale * 100)}%</strong>
                      </span>
                      <input
                        type="range"
                        min="0.7"
                        max="1.5"
                        step="0.05"
                        aria-label={t("characterSize")}
                        value={scale}
                        onChange={(event) =>
                          setScale(Number(event.target.value))
                        }
                        onPointerUp={(event) =>
                          void run({
                            type: "settings.update",
                            scale: Number(event.currentTarget.value),
                          })
                        }
                        onKeyUp={(event) =>
                          void run({
                            type: "settings.update",
                            scale: Number(event.currentTarget.value),
                          })
                        }
                      />
                    </label>
                    <div className="setting-row">
                      <div>
                        <h3>{t("activityLevel")}</h3>
                        <p>{t("activityLevelHint")}</p>
                      </div>
                      <select
                        aria-label={t("activityLevel")}
                        value={state.settings.activityLevel}
                        disabled={saving}
                        onChange={(event) =>
                          void run({
                            type: "settings.update",
                            activityLevel: event.target.value as
                              "calm" | "normal" | "lively",
                          })
                        }
                      >
                        <option value="calm">{t("activityCalm")}</option>
                        <option value="normal">{t("activityNormal")}</option>
                        <option value="lively">{t("activityLively")}</option>
                      </select>
                    </div>
                    <div className="setting-row">
                      <div>
                        <h3>{t("sleepAfter")}</h3>
                        <p>{t("sleepAfterHint")}</p>
                      </div>
                      <select
                        aria-label={t("sleepAfter")}
                        value={state.settings.sleepMinutes}
                        disabled={saving}
                        onChange={(event) =>
                          void run({
                            type: "settings.update",
                            sleepMinutes: Number(event.target.value),
                          })
                        }
                      >
                        {sleepDurations.map((minutes) => (
                          <option key={minutes} value={minutes}>
                            {minutes
                              ? t("sleepAfterMinutes", { minutes })
                              : t("sleepNever")}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="setting-row">
                      <div>
                        <h3>{t("showPet")}</h3>
                      </div>
                      <Switch
                        aria-label={t("showPet")}
                        checked={companionVisible}
                        disabled={saving}
                        onCheckedChange={(visible) =>
                          void run(() =>
                            desktopControls.setCompanionVisible(visible),
                          )
                        }
                      />
                    </div>
                  </div>
                  <button
                    className="text-action"
                    onClick={() => void run(desktopControls.resetCompanion)}
                  >
                    {t("resetPosition")}
                    <ArrowUpRight size={14} />
                  </button>
                </>
              )}
              {selected === "notificationSettings" && (
                <div className="setting-group">
                  <div className="setting-row">
                    <div>
                      <h3>{t("notifications")}</h3>
                      <p>{t("notificationHint")}</p>
                    </div>
                    <Switch
                      aria-label={t("notifications")}
                      checked={state.settings.notifications}
                      disabled={saving}
                      onCheckedChange={(notifications) =>
                        void run({ type: "settings.update", notifications })
                      }
                    />
                  </div>
                  <div className="setting-row">
                    <div>
                      <h3>{t("quiet")}</h3>
                      <p>{t("quietHint")}</p>
                    </div>
                    <Switch
                      aria-label={t("quiet")}
                      checked={state.settings.quietUntil > Date.now()}
                      disabled={saving}
                      onCheckedChange={(quiet) =>
                        void run({
                          type: "settings.update",
                          quietUntil: quiet ? Date.now() + 30 * 60_000 : 0,
                        })
                      }
                    />
                  </div>
                </div>
              )}
              {selected === "about" && (
                <div className="about-content">
                  <div className="about-profile">
                    <span className="about-mark remy-mark" aria-hidden />
                    <div>
                      <h3>
                        Remy <span>by ReMe</span>
                      </h3>
                      <p>{t("aboutHint")}</p>
                      <span className="about-version">
                        {t("versionLabel")} {version}
                      </span>
                    </div>
                  </div>
                  <div className="about-links">
                    {mobile && (
                      <button
                        type="button"
                        onClick={() =>
                          void run({
                            type: "link.open",
                            url: `${githubUrl}/releases`,
                          })
                        }
                      >
                        <Download size={18} aria-hidden />
                        {t("viewReleases")}
                        <ArrowUpRight size={12} aria-hidden />
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() =>
                        void run({
                          type: "link.open",
                          url: githubUrl,
                        })
                      }
                    >
                      <span className="github-mark" aria-hidden />
                      {t("openGithub")}
                      <ArrowUpRight size={12} aria-hidden />
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        void run({
                          type: "link.open",
                          url: "https://reme.agentscope.io",
                        })
                      }
                    >
                      <Globe size={18} strokeWidth={1.7} aria-hidden />
                      {t("openDocs")}
                      <ArrowUpRight size={12} aria-hidden />
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </SplitPane>
    </section>
  );
}
