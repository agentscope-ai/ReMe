import { useState, type ReactNode } from "react";
import {
  ArrowUpRight,
  Bell,
  Download,
  Globe,
  Languages,
  RotateCcw,
} from "lucide-react";
import type {
  StudioAction,
  StudioState,
} from "../../../client/src/protocol.ts";
import { errorText, translator } from "../../../client/src/i18n.ts";
import type { NavigationGuard } from "../../../client/src/backend.ts";
import { useHost } from "../host.ts";
import DeviceSettingsReset from "../device-settings-reset.tsx";
import { Switch } from "../ui.tsx";
import SelectField from "../select-field.tsx";
import LocationPreferences from "./location.tsx";
import VoiceSettings from "../speech/settings.tsx";
import BackendSettingsPanel from "../backend-settings.tsx";
import { backendSections, type SettingsSection } from "./model.ts";
import { githubUrl } from "../links.ts";
import SettingsCard from "./card.tsx";

export type PreferenceControls = {
  state: StudioState;
  saving: boolean;
  run: (value: StudioAction | (() => Promise<void>)) => Promise<boolean>;
};

export default function SettingsFields({
  state,
  version,
  selected,
  open,
  addingConnection = false,
  desktop = false,
  companionVisible = false,
  registerGuard,
  appearance,
  companion,
  renderSection,
  releases,
}: {
  state: StudioState;
  version: string;
  selected: SettingsSection;
  open: boolean;
  addingConnection?: boolean;
  desktop?: boolean;
  companionVisible?: boolean;
  registerGuard?: (guard: NavigationGuard | null) => void;
  appearance: (controls: PreferenceControls) => ReactNode;
  companion?: (controls: PreferenceControls) => ReactNode;
  renderSection?: (controls: PreferenceControls) => ReactNode;
  releases?: string;
}) {
  const { action } = useHost();
  const t = translator(state.settings.language);
  const [error, setError] = useState<unknown>(null);
  const [saving, setSaving] = useState(false);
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

  const controls = { state, saving, run };
  const systemStatus = state.systemNotificationStatus;
  const backendSection = backendSections[selected];
  const issue =
    error !== null
      ? errorText(error, state.settings.language)
      : state.settingsError && !addingConnection
        ? state.settingsError
        : selected === "connectionSettings" && state.connection !== "connected"
          ? state.connectionError
          : "";
  return (
    <div className="settings-content" data-settings-section={selected}>
      {issue && (
        <div className="action-error" role="alert">
          {issue}
        </div>
      )}
      {selected === "advancedSettings" && (
        <SettingsCard
          icon={RotateCcw}
          title={t("resetDeviceSettings")}
          description={t(
            desktop ? "resetDesktopSettingsHint" : "resetDeviceSettingsHint",
          )}
          className="settings-reset-card"
        >
          <DeviceSettingsReset state={state} desktop={desktop} />
        </SettingsCard>
      )}
      {backendSection && (
        <BackendSettingsPanel
          clientInfo={state.clientInfo}
          language={state.settings.language}
          active={open}
          registerGuard={registerGuard}
          section={backendSection}
          speechPreferences={(disabled) => (
            <VoiceSettings state={state} run={run} disabled={disabled} />
          )}
        />
      )}
      {renderSection?.(controls)}
      {selected === "locationSettings" && <LocationPreferences {...controls} />}
      {selected === "appearance" && (
        <>
          <SettingsCard
            icon={Languages}
            title={t("interfaceLanguage")}
            description={`${t("chinese")} / ${t("english")}`}
            className="settings-inline-card"
          >
            <SelectField
              label={t("interfaceLanguage")}
              value={state.settings.language}
              disabled={saving}
              options={[
                { value: "zh", label: t("chinese") },
                { value: "en", label: t("english") },
              ]}
              onChange={(language) =>
                void run({
                  type: "settings.update",
                  language,
                })
              }
            />
          </SettingsCard>
          {appearance(controls)}
        </>
      )}
      {selected === "desktopCompanion" && companion?.(controls)}
      {selected === "notificationSettings" && (
        <SettingsCard icon={Bell} title={t("notificationDelivery")}>
          <div className="setting-row">
            <div>
              <h3>{t("notifications")}</h3>
              <p>
                {t(
                  systemStatus === "unavailable"
                    ? "notificationsUnavailable"
                    : systemStatus === "permissionDenied"
                      ? "notificationsPermissionDenied"
                      : systemStatus === "permissionRequired"
                        ? "notificationsPermissionRequired"
                        : "notificationHint",
                )}
              </p>
            </div>
            <Switch
              aria-label={t("notifications")}
              checked={
                state.settings.notifications && systemStatus === "available"
              }
              disabled={
                saving ||
                systemStatus === "unavailable" ||
                systemStatus === "permissionDenied"
              }
              onCheckedChange={(notifications) =>
                void run({ type: "settings.update", notifications })
              }
            />
          </div>
          {desktop && (
            <div className="setting-row">
              <div>
                <h3>{t("companionReminders")}</h3>
                <p>
                  {t(
                    companionVisible
                      ? "companionRemindersHint"
                      : "companionRemindersHidden",
                  )}
                </p>
              </div>
              <Switch
                aria-label={t("companionReminders")}
                checked={state.settings.companionReminders}
                disabled={saving}
                onCheckedChange={(companionReminders) =>
                  void run({ type: "settings.update", companionReminders })
                }
              />
            </div>
          )}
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
        </SettingsCard>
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
            {releases && (
              <button
                type="button"
                onClick={() => void run({ type: "link.open", url: releases })}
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
  );
}
