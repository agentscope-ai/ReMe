import { dialog, Menu, MenuItem } from "electron";
import type { AnimationManifest } from "../protocol.ts";
import type { ClientController } from "../../../client/src/controller.ts";
import type { DesktopWindows } from "./windows.ts";
import {
  animationLabels,
  errorText,
  languages,
  translator,
  type Language,
} from "../../../client/src/i18n.ts";

export function macSettingsMenu(windows: DesktopWindows, language: Language) {
  if (process.platform !== "darwin") return;
  const menu = Menu.getApplicationMenu();
  const appMenu = menu?.items[0]?.submenu;
  if (!menu || !appMenu) return;
  const settings = new MenuItem({
    label: translator(language)("settingsMenu"),
    accelerator: "Command+,",
    click: () => windows.openSettings(),
  });
  appMenu.insert(1, new MenuItem({ type: "separator" }));
  appMenu.insert(2, settings);
  Menu.setApplicationMenu(menu);
  return (language: Language) => {
    const label = translator(language)("settingsMenu");
    if (settings.label !== label) {
      settings.label = label;
      Menu.setApplicationMenu(menu);
    }
  };
}

/** The desktop pet and operating system tray share native controls. */
export function desktopMenu(
  controller: ClientController,
  windows: DesktopWindows,
  manifest: AnimationManifest,
  quit: () => void,
  refresh: () => void,
  ownsBackend: boolean,
): Menu {
  const { state } = controller;
  const t = translator(state.settings.language);
  const quiet = state.settings.quietUntil > Date.now();
  const busy = Boolean(state.pending?.streaming) || state.status === "active";
  const settings = (update: Parameters<ClientController["settings"]>[0]) => {
    void controller.settings(update).catch((error: unknown) => {
      dialog.showErrorBox(
        t("operationFailed"),
        errorText(error, state.settings.language),
      );
    });
  };
  return Menu.buildFromTemplate([
    { id: "chat", label: t("openChat"), click: () => windows.openChat() },
    {
      id: "unread",
      label: state.unread
        ? t("unreadReminders", { count: state.unread })
        : t("noUnread"),
      enabled: state.unread > 0,
      click: () => windows.openChat(),
    },
    {
      id: "read-all",
      label: t("markAllRead"),
      enabled: state.unread > 0,
      click: () => controller.markAllRead(),
    },
    { type: "separator" },
    {
      id: "animations",
      label: t("playAnimation"),
      enabled: !busy,
      submenu: manifest.animations.map((clip) => ({
        id: `animation:${clip.id}`,
        label: t(animationLabels[clip.id]),
        click: () => controller.preview(clip.id),
      })),
    },
    {
      id: "quiet",
      label: t(quiet ? "resumeReminders" : "quiet"),
      click: () =>
        settings({ quietUntil: quiet ? 0 : Date.now() + 30 * 60_000 }),
    },
    {
      id: "scale",
      label: t("characterSize"),
      submenu: [...new Set([0.75, 1, 1.25, 1.5, state.settings.scale])]
        .sort((a, b) => a - b)
        .map((scale) => ({
          id: `scale:${scale}`,
          label: `${scale * 100}%`,
          type: "radio" as const,
          checked: state.settings.scale === scale,
          click: () => settings({ scale }),
        })),
    },
    {
      id: "notifications",
      label: t("notifications"),
      type: "checkbox",
      checked: state.settings.notifications,
      click: () => settings({ notifications: !state.settings.notifications }),
    },
    {
      id: "settings",
      label: t("settingsMenu"),
      click: () => windows.openSettings(),
    },
    {
      id: "voice",
      label: t("voiceEnabled"),
      type: "checkbox",
      checked: state.settings.voiceEnabled,
      enabled: state.speech.tts,
      click: () => settings({ voiceEnabled: !state.settings.voiceEnabled }),
    },
    {
      id: "speech-stop",
      label: t("stopSpeech"),
      enabled: Boolean(state.speech.playback || state.speech.capture),
      click: () => controller.speech.cancel(),
    },
    {
      id: "language",
      label: t("language"),
      submenu: languages.map((language) => ({
        id: `language:${language}`,
        label: t(language === "zh" ? "chinese" : "english"),
        type: "radio" as const,
        checked: state.settings.language === language,
        click: () => settings({ language }),
      })),
    },
    { type: "separator" },
    {
      id: "reset",
      label: t("resetPosition"),
      click: () => windows.resetPosition(),
    },
    {
      id: "visibility",
      label: t(windows.companionVisible ? "hideCharacter" : "showCharacter"),
      click: () => {
        windows.setCompanionVisibility(!windows.companionVisible);
        refresh();
      },
    },
    { type: "separator" },
    {
      id: "quit",
      label: t(ownsBackend ? "quitWithBackend" : "quit"),
      click: quit,
    },
  ]);
}
