import { useLayoutEffect, useRef } from "react";
import { ChevronRight } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import { connectionName } from "../../../client/src/settings.ts";
import {
  agentPreset,
  type NavigationGuard,
} from "../../../client/src/backend.ts";
import { useBackendRequest } from "../backend-access.tsx";
import { DesktopConnections } from "./connection-list.tsx";
import SplitPane, { SidebarHeading } from "./split-pane.tsx";
import SettingsFields from "../settings/fields.tsx";
import {
  backendSections,
  connectionStatus,
  desktopGroups,
  sections,
  settingsSectionAvailable,
  useSettingsSection,
  type SettingsSection,
} from "../settings/model.ts";
import {
  CompanionPreferences,
  DesktopAppearance,
  DataReporting,
} from "./preferences.tsx";
import "./settings.css";

type SettingsGroup = {
  label: (typeof desktopGroups)[number][0];
  items: (typeof sections)[number][];
};

export default function DesktopSettings({
  state,
  version,
  companionVisible = false,
  desktop = true,
  windowTransparency = false,
  open,
  collapsed,
  navigate = (next) => next(),
  onSectionChange,
  onNavigate,
}: {
  state: StudioState;
  version: string;
  companionVisible?: boolean;
  desktop?: boolean;
  windowTransparency?: boolean;
  open: boolean;
  collapsed?: boolean;
  navigate?: NavigationGuard;
  onSectionChange?: (section: string | null) => void;
  onNavigate?: () => void;
}) {
  const [section, select] = useSettingsSection(desktop);
  const heading = useRef<HTMLHeadingElement>(null);
  const t = translator(state.settings.language);
  const groups: SettingsGroup[] = desktopGroups.map(([label, keys]) => ({
    label,
    items: keys.flatMap((key) =>
      sections.filter(
        ([id]) => id === key && settingsSectionAvailable(id, desktop),
      ),
    ),
  }));
  const current = section?.[0];
  const move = (target: SettingsSection | null) => {
    if ((current ?? null) === target) return;
    const next = () => {
      select(target);
      if (target) onNavigate?.();
    };
    if (
      current &&
      target &&
      backendSections[current] &&
      backendSections[target]
    )
      next();
    else navigate(next);
  };
  useLayoutEffect(() => {
    onSectionChange?.(current ?? null);
  }, [current, onSectionChange]);
  useLayoutEffect(() => {
    if (!open) return;
    const element = heading.current;
    const scroll = element?.closest(".settings-detail");
    if (scroll) scroll.scrollTop = 0;
    element?.focus({ preventScroll: true });
  }, [current, open]);

  return (
    <section className="settings-layout" aria-label={t("desktopSettings")}>
      <SplitPane
        name="settings"
        language={state.settings.language}
        collapsed={collapsed}
        path={
          current
            ? [
                { label: t("settings"), onSelect: () => move(null) },
                { label: t(current) },
              ]
            : [{ label: t("settings") }]
        }
        actions={
          collapsed && (
            <select
              className="settings-category-select"
              aria-label={t("settingsCategories")}
              value={current ?? ""}
              onChange={(event) =>
                move((event.target.value || null) as SettingsSection | null)
              }
            >
              <option value="">{t("settings")}</option>
              {groups.map(({ label, items }) => (
                <optgroup key={label} label={t(label)}>
                  {items.map(([id]) => (
                    <option key={id} value={id}>
                      {t(id)}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          )
        }
        sidebar={
          <>
            <SidebarHeading title={t("settings")} />
            <nav className="settings-nav" aria-label={t("settingsCategories")}>
              {groups.map(({ label, items }) => (
                <div className="settings-nav-group" key={label}>
                  <h3>{t(label)}</h3>
                  {items.map(([id, Icon]) => (
                    <button
                      key={id}
                      type="button"
                      className="settings-nav-item"
                      aria-current={current === id ? "page" : undefined}
                      onClick={() => move(id)}
                    >
                      <Icon size={16} aria-hidden />
                      {t(id)}
                    </button>
                  ))}
                </div>
              ))}
            </nav>
          </>
        }
      >
        <div className="settings-detail">
          <div className="settings-detail-inner" data-section={current}>
            <div className="desktop-settings-heading">
              <h2 ref={heading} tabIndex={-1}>
                {t(current ?? "settings")}
              </h2>
            </div>
            {section ? (
              <>
                {section[2] && current !== "about" && (
                  <p className="page-description">{t(section[2])}</p>
                )}
                <SettingsFields
                  desktop={desktop}
                  companionVisible={companionVisible}
                  state={state}
                  version={version}
                  selected={section[0]}
                  open={open}
                  appearance={(controls) => (
                    <DesktopAppearance
                      {...controls}
                      windowTransparency={windowTransparency}
                    />
                  )}
                  companion={(controls) => (
                    <CompanionPreferences
                      {...controls}
                      companionVisible={companionVisible}
                    />
                  )}
                  renderSection={(controls) =>
                    current === "connectionSettings" ? (
                      <DesktopConnections state={state} native={desktop} />
                    ) : current === "dataReporting" ? (
                      <DataReporting {...controls} />
                    ) : null
                  }
                />
              </>
            ) : (
              <SettingsOverview
                state={state}
                groups={groups}
                version={version}
                companionVisible={companionVisible}
                onSelect={move}
              />
            )}
          </div>
        </div>
      </SplitPane>
    </section>
  );
}

function SettingsOverview({
  state,
  groups,
  version,
  companionVisible,
  onSelect,
}: {
  state: StudioState;
  groups: SettingsGroup[];
  version: string;
  companionVisible: boolean;
  onSelect: (id: SettingsSection) => void;
}) {
  const { launch } = useBackendRequest();
  const { settings, clientInfo, collector } = state;
  const t = translator(settings.language);
  const { connectionMode, endpoint, theme, notifications, quietUntil } =
    settings;
  const connected = state.connection === "connected";
  const connection = state.connections[endpoint];
  const workspace = clientInfo?.workspace_dir;
  const parts = workspace?.split(/[\\/]+/).filter(Boolean) ?? [];
  const workspaceSummary =
    parts.length > 3 ? "…/" + parts.slice(-3).join("/") : workspace;
  const reporting =
    !connectionMode || connectionMode === "local"
      ? t("reportingNeedsRemoteSummary")
      : !connected
        ? t(connectionStatus(state))
        : !collector?.available
          ? t("reportingUnavailableSummary")
          : collector.sources
              .map((source) => (source === "codex" ? "Codex" : "Claude Code"))
              .join(" · ") || t("collectionDisabled");
  const model =
    connected && launch && launch.answer.cli_args.config !== "setup"
      ? (agentPreset(launch.answer)?.label ?? t("backendCustomHarness"))
      : t("modelSettingsHint");
  const status = (enabled: boolean) =>
    t(enabled ? "settingsOn" : "settingsOff");
  const summaries = {
    connectionSettings:
      connectionMode || connected
        ? [
            connection?.name ||
              (connectionMode === "local"
                ? t("localService")
                : connectionName(endpoint)),
            endpoint,
          ]
            .filter(Boolean)
            .join(" · ")
        : t("selectConnection"),
    dataReporting: reporting,
    locationSettings: state.location
      ? status(state.location.mode !== "off")
      : t("locationUnsupported"),
    workspaceSettings: workspaceSummary ?? t(connectionStatus(state)),
    modelSettings: model,
    speechSettings:
      connected && clientInfo
        ? t("speechSettingsSummary", {
            asr: status(state.speech.asr),
            tts: status(
              state.speech.tts &&
                settings.voiceEnabled &&
                settings.voiceReplies,
            ),
          })
        : t("speechSettingsHint"),
    appearance: t(
      theme === "system"
        ? "systemTheme"
        : theme === "light"
          ? "lightTheme"
          : "darkTheme",
    ),
    desktopCompanion: t(
      companionVisible ? "companionShown" : "companionHidden",
    ),
    notificationSettings: t("notificationSettingsSummary", {
      notifications: status(notifications),
      quiet: status(quietUntil > Date.now()),
    }),
    advancedSettings: t("resetDeviceSettings"),
    about: t("versionLabel") + " " + version,
  } satisfies Record<SettingsSection, string>;
  return (
    <div className="desktop-settings-overview">
      {state.settingsError && (
        <p className="action-error" role="alert">
          {state.settingsError}
        </p>
      )}
      {groups.map(({ label, items }) => (
        <section key={label} aria-labelledby={label}>
          <h3 id={label}>{t(label)}</h3>
          <div className="desktop-settings-cards">
            {items.map(([id, Icon]) => {
              const connectionCard = id === "connectionSettings";
              const wide =
                items.length % 2 === 1 &&
                (connectionCard || id === "notificationSettings");
              const summary = summaries[id];
              return (
                <button
                  key={id}
                  type="button"
                  className="desktop-settings-card"
                  data-wide={wide || undefined}
                  aria-label={t(id)}
                  aria-describedby={`settings-summary-${id}${connectionCard ? " settings-connection-status" : ""}`}
                  onClick={() => onSelect(id)}
                >
                  <span className="desktop-settings-card-icon" aria-hidden>
                    <Icon size={17} />
                  </span>
                  <span className="desktop-settings-card-title">{t(id)}</span>
                  {connectionCard && (
                    <span
                      id="settings-connection-status"
                      className="desktop-settings-card-status"
                      data-connected={connected || undefined}
                    >
                      {t(connectionStatus(state))}
                    </span>
                  )}
                  <span
                    className="desktop-settings-card-summary"
                    id={`settings-summary-${id}`}
                    title={id === "workspaceSettings" ? workspace : summary}
                  >
                    {summary}
                  </span>
                  <ChevronRight
                    className="desktop-settings-card-arrow"
                    size={16}
                    aria-hidden
                  />
                </button>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}
