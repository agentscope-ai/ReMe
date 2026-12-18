import { ChevronRight } from "lucide-react";
import { useState } from "react";
import type { NavigationGuard } from "../../../client/src/backend.ts";
import { translator } from "../../../client/src/i18n.ts";
import type { StudioState } from "../../../client/src/protocol.ts";
import { connectionMode } from "../../../client/src/settings.ts";
import ConnectionList, { AddConnection } from "./connection-list.tsx";
import SettingsFields from "../settings/fields.tsx";
import {
  sections,
  desktopGroups,
  settingsSectionAvailable,
  useSettingsSection,
  type SettingsSection,
} from "../settings/model.ts";
import { githubUrl } from "../links.ts";
import ThemePicker from "../settings/theme.tsx";
import MobilePage from "./page.tsx";

const groups = desktopGroups.map(
  ([heading, ids]) =>
    [heading, ids.filter((id) => settingsSectionAvailable(id, false))] as const,
);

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
              {section[2] &&
                current !== "about" &&
                current !== "connectionSettings" && (
                  <p className="page-description">{t(section[2])}</p>
                )}
              <SettingsFields
                state={state}
                version={version}
                selected={section[0]}
                open={open}
                addingConnection={adding}
                registerGuard={registerGuard}
                appearance={(controls) => <ThemePicker {...controls} />}
                renderSection={() =>
                  current === "connectionSettings" && (
                    <>
                      <div className="setting-group">
                        <ConnectionList
                          state={state}
                          adding={adding}
                          setAdding={setAdding}
                        />
                      </div>
                      {state.connection !== "connected" &&
                        (mode === "local" || mode === "selfHosted") && (
                          <details className="backend-start-command">
                            <summary>{t("backendStartCommand")}</summary>
                            <code>reme start config=proactive</code>
                          </details>
                        )}
                    </>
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
