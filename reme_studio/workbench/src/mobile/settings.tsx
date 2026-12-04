import { ChevronRight } from "lucide-react";
import { useState } from "react";
import type { NavigationGuard } from "../../../client/src/backend.ts";
import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import { connectionMode } from "../../../client/src/settings.ts";
import { AddConnection } from "../connection-list.tsx";
import SettingsFields, {
  type PreferenceControls,
} from "../settings/fields.tsx";
import {
  sections,
  useSettingsSection,
  type SettingsSection,
} from "../settings/model.ts";
import { githubUrl } from "../links.ts";
import MobilePage from "./page.tsx";

const groups = [
  ["general", ["appearance", "notificationSettings"]],
  [
    "settingsServiceGroup",
    [
      "connectionSettings",
      "workspaceSettings",
      "modelSettings",
      "speechSettings",
    ],
  ],
  ["settingsMaintenanceGroup", ["advancedSettings", "about"]],
] as const;

export default function MobileSettings({
  state,
  version,
  open,
  registerGuard,
}: {
  state: StudioState;
  version: string;
  open: boolean;
  registerGuard: (guard: NavigationGuard | null) => void;
}) {
  const t = translator(state.settings.language);
  const [section, select] = useSettingsSection(false);
  const [adding, setAdding] = useState(false);
  const current = section?.[0];
  const label = (id: SettingsSection) =>
    t(id === "about" ? "versionAndUpdates" : id);
  const mode =
    state.settings.connectionMode ?? connectionMode(state.settings.endpoint);
  return (
    <section className="settings-layout" aria-label={t("desktopSettings")}>
      <MobilePage
        title={current ? label(current) : t("settings")}
        actions={
          current === "connectionSettings" &&
          Object.keys(state.connections).length > 0 && (
            <AddConnection
              language={state.settings.language}
              onClick={() => setAdding(true)}
            />
          )
        }
      >
        {section ? (
          <div className="settings-detail">
            <div className="settings-detail-inner">
              {current !== "about" && current !== "connectionSettings" && (
                <p className="page-description">{t(section[2])}</p>
              )}
              <SettingsFields
                state={state}
                version={version}
                selected={section[0]}
                open={open}
                addingConnection={adding}
                setAddingConnection={setAdding}
                registerGuard={registerGuard}
                appearance={(controls) => <MobileTheme {...controls} />}
                connectionExtras={() =>
                  state.connection !== "connected" &&
                  (mode === "local" || mode === "selfHosted") && (
                    <details className="backend-start-command">
                      <summary>{t("backendStartCommand")}</summary>
                      <code>reme start config=proactive</code>
                    </details>
                  )
                }
                releases={githubUrl + "/releases"}
              />
            </div>
          </div>
        ) : (
          <div className="mobile-settings-home">
            {groups.map(([heading, ids]) => (
              <section key={heading}>
                <h2>{t(heading)}</h2>
                <div className="mobile-settings-links">
                  {ids.map((id) => {
                    const Icon = sections.find(([key]) => key === id)![1];
                    return (
                      <button
                        key={id}
                        className="mobile-setting-link"
                        type="button"
                        onClick={() => {
                          setAdding(false);
                          select(id);
                        }}
                      >
                        <Icon size={22} aria-hidden />
                        <span>{label(id)}</span>
                        <ChevronRight size={17} aria-hidden />
                      </button>
                    );
                  })}
                </div>
              </section>
            ))}
          </div>
        )}
      </MobilePage>
    </section>
  );
}

function MobileTheme({ state, saving, run }: PreferenceControls) {
  const t = translator(state.settings.language);
  return (
    <div className="setting-group">
      <label className="setting-row">
        <strong>{t("theme")}</strong>
        <select
          value={state.settings.theme}
          disabled={saving}
          onChange={(event) =>
            void run({
              type: "settings.update",
              theme: event.target.value as StudioState["settings"]["theme"],
            })
          }
        >
          <option value="system">{t("systemTheme")}</option>
          <option value="light">{t("lightTheme")}</option>
          <option value="dark">{t("darkTheme")}</option>
        </select>
      </label>
    </div>
  );
}
