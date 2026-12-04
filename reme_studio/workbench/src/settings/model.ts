import {
  AudioLines,
  Bell,
  Cable,
  Cpu,
  FolderOpen,
  Info,
  Palette,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import type { BackendSettingsSection } from "../backend-settings.tsx";
import type { StudioState } from "../../../client/src/protocol.ts";
import { useNavigationState } from "../navigation.tsx";
export const sections = [
  ["appearance", Palette, "appearanceHint"],
  ["connectionSettings", Cable, "connectionSettingsHint"],
  ["workspaceSettings", FolderOpen, "workspaceSettingsHint"],
  ["modelSettings", Cpu, "modelSettingsHint"],
  ["speechSettings", AudioLines, "speechSettingsHint"],
  ["desktopCompanion", Sparkles, "remyHint"],
  ["notificationSettings", Bell, "notificationSettingsHint"],
  ["advancedSettings", SlidersHorizontal, "resetDeviceSettingsHint"],
  ["about", Info, "aboutHint"],
] as const;

export const desktopGroups = [
  [
    "settingsServiceGroup",
    [
      "connectionSettings",
      "workspaceSettings",
      "modelSettings",
      "speechSettings",
    ],
  ],
  [
    "settingsDeviceGroup",
    ["appearance", "desktopCompanion", "notificationSettings"],
  ],
  ["settingsMaintenanceGroup", ["advancedSettings", "about"]],
] as const;

export const backendSections: Partial<Record<string, BackendSettingsSection>> =
  {
    workspaceSettings: "workspace",
    modelSettings: "model",
    speechSettings: "speech",
  };

export type SettingsSection = (typeof sections)[number][0];

export function useSettingsSection(allowCompanion: boolean) {
  const [id, select] = useNavigationState<SettingsSection | null>(
    "settings",
    "section",
    null,
  );
  const section = sections.find(
    ([key]) => key === id && (allowCompanion || key !== "desktopCompanion"),
  );
  return [section, select] as const;
}

export function connectionStatus(state: StudioState) {
  switch (state.connection) {
    case "connected":
      return "connected";
    case "connecting":
      return "backendConnecting";
    case "reconnecting":
      return "serviceReconnecting";
    default:
      return "serviceDisconnected";
  }
}
