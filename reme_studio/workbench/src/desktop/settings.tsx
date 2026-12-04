import { useLayoutEffect, useRef, useState } from "react";
import { Cable, FolderOpen, Radio } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import type { NavigationGuard } from "../../../client/src/backend.ts";
import { AddConnection } from "../connection-list.tsx";
import SplitPane, { SidebarHeading } from "./split-pane.tsx";
import SettingsFields from "../settings/fields.tsx";
import {
  backendSections,
  connectionStatus,
  desktopGroups,
  sections,
  useSettingsSection,
  type SettingsSection,
} from "../settings/model.ts";
import {
  CompanionPreferences,
  DesktopAppearance,
  DialogueCollection,
} from "./preferences.tsx";
import "./settings.css";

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
  const [adding, setAdding] = useState(false);
  const heading = useRef<HTMLHeadingElement>(null);
  const t = translator(state.settings.language);
  const groups = desktopGroups.map(([label, keys]) => ({
    label,
    items: keys.flatMap((key) =>
      sections.filter(
        ([id]) => id === key && (desktop || id !== "desktopCompanion"),
      ),
    ),
  }));
  const current = section?.[0];
  const move = (target: SettingsSection | null) => {
    if ((current ?? null) === target) return;
    const next = () => {
      setAdding(false);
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
              {current === "connectionSettings" &&
                Object.keys(state.connections).length > 0 && (
                  <AddConnection
                    labeled
                    language={state.settings.language}
                    onClick={() => setAdding(true)}
                  />
                )}
            </div>
            {section ? (
              <>
                {current !== "about" && (
                  <p className="page-description">{t(section[2])}</p>
                )}
                <SettingsFields
                  state={state}
                  version={version}
                  selected={section[0]}
                  open={open}
                  addingConnection={adding}
                  setAddingConnection={setAdding}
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
                  connectionExtras={(controls) => (
                    <DialogueCollection {...controls} />
                  )}
                />
              </>
            ) : (
              <SettingsOverview state={state} onSelect={move} />
            )}
          </div>
        </div>
      </SplitPane>
    </section>
  );
}

function SettingsOverview({
  state,
  onSelect,
}: {
  state: StudioState;
  onSelect: (id: SettingsSection) => void;
}) {
  const t = translator(state.settings.language);
  const connection = state.connections[state.settings.endpoint];
  const workspace = state.clientInfo?.workspace_dir;
  const sources = state.collector?.sources ?? [];
  return (
    <div className="desktop-settings-overview">
      {state.settingsError && (
        <p className="action-error" role="alert">
          {state.settingsError}
        </p>
      )}
      <section className="desktop-settings-summary">
        <Cable size={22} aria-hidden />
        <h3>{t("connectionSettings")}</h3>
        <p>{t(connectionStatus(state))}</p>
        {connection && (
          <p title={state.settings.endpoint}>
            {connection.name || state.settings.endpoint}
          </p>
        )}
        <button
          className="secondary"
          onClick={() => onSelect("connectionSettings")}
        >
          {t("openConnectionSettings")}
        </button>
      </section>
      <section className="desktop-settings-summary">
        <FolderOpen size={22} aria-hidden />
        <h3>{t("workspaceSettings")}</h3>
        <p title={workspace}>{workspace ?? t("workspaceUnavailable")}</p>
        <button
          className="secondary"
          onClick={() => onSelect("workspaceSettings")}
        >
          {t("workspaceSettings")}
        </button>
      </section>
      {state.collector && (
        <section className="desktop-settings-summary">
          <Radio size={22} aria-hidden />
          <h3>{t("localDialogueSources")}</h3>
          <p>
            {sources
              .map((source) => (source === "codex" ? "Codex" : "Claude Code"))
              .join(" · ") || t("collectionDisabled")}
          </p>
          <button
            className="secondary"
            onClick={() => onSelect("connectionSettings")}
          >
            {t("openConnectionSettings")}
          </button>
        </section>
      )}
    </div>
  );
}
