/// <reference types="electron-vite/node" />

import { BehaviorController } from "./behavior.ts";
import {
  defaultLanguage,
  errorText,
  serializeError,
  translate,
  UiError,
} from "../../../client/src/i18n.ts";
import {
  app,
  autoUpdater as nativeUpdater,
  clipboard,
  dialog,
  globalShortcut,
  ipcMain,
  nativeImage,
  nativeTheme,
  powerMonitor,
  protocol,
  shell,
  Tray,
} from "electron";
import { readFile, realpath, stat } from "node:fs/promises";
import { existsSync, mkdirSync, watch } from "node:fs";
import path from "node:path";
import electronUpdater from "electron-updater";
import { fileURLToPath } from "node:url";
import { resolveWorkspaceLink } from "../../../client/src/links.ts";
import {
  ClientController,
  validateItemTarget,
} from "../../../client/src/controller.ts";
import { loadAssets } from "./assets.ts";
import { Storage } from "./storage.ts";
import { desktopLocation } from "./location.ts";
import { DesktopCollector } from "./collector.ts";
import { DesktopBackend, setupWorkspace } from "./backend.ts";
import { DesktopWindows } from "./windows.ts";
import { desktopMenu, macSettingsMenu } from "./menu.ts";
import { SystemNotifications } from "./system-notifications.ts";
import { isTrustedSender } from "./ipc.ts";
import { viewState } from "./view-state.ts";
import { DesktopUpdater } from "./updater.ts";
import {
  dialogueSources,
  WORKBENCH_PAGES,
} from "../../../client/src/protocol.ts";
import { channels } from "../protocol.ts";
import type { DesktopAction } from "../protocol.ts";
import studioIconPath from "../../../workbench/public/reme-app-icon.png?asset";
import macIconPath from "../../assets/reme-mac-icon.png?asset";
import trayTemplatePath from "../../assets/remeTrayTemplate.png?asset";
import trayTemplateRetinaPath from "../../assets/remeTrayTemplate@2x.png?asset";

declare const __STUDIO_VERSION__: string;

const here = path.dirname(fileURLToPath(import.meta.url));
app.setName("ReMe Studio");
if (process.platform === "win32")
  app.setAppUserModelId("io.agentscope.reme.desktop");
if (process.env.REME_DESKTOP_DATA_DIR) {
  const userData = path.resolve(process.env.REME_DESKTOP_DATA_DIR);
  mkdirSync(userData, { recursive: true });
  app.setPath("userData", userData);
}
protocol.registerSchemesAsPrivileged([
  {
    scheme: "reme-assets",
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      corsEnabled: true,
    },
  },
]);

if (!app.requestSingleInstanceLock()) app.quit();
else {
  let windows: DesktopWindows | undefined;
  let collector: DesktopCollector | undefined;
  let backend: DesktopBackend | undefined;
  let controller: ClientController | undefined;
  let tray: Tray | undefined;
  let notifications: SystemNotifications | undefined;
  let companionMenu: Electron.Menu | undefined;
  let refreshTray = () => {};
  let quitting = false;
  let stopSettingsWatch: (() => void) | undefined;
  let language = defaultLanguage;
  const closeCompanionMenu = () => {
    const menu = companionMenu;
    if (!menu) return;
    companionMenu = undefined;
    if (!windows!.companion.isDestroyed()) menu.closePopup(windows!.companion);
    controller!.setMenuOpen(false);
  };
  app.on("second-instance", () => windows?.openChat());
  app.on("activate", () => {
    if (controller?.state.surface?.kind !== "menu") windows?.openChat();
  });
  app.on("window-all-closed", () => {});
  const beforeQuit = (event: Electron.Event) => {
    if (!controller) {
      quitting = true;
      return;
    }
    event.preventDefault();
    if (quitting) return;
    quitting = true;
    const deadline = setTimeout(() => {
      console.error("ReMe Studio exceeded its 10s shutdown deadline.");
      app.exit(1);
    }, 10000);
    stopSettingsWatch?.();
    closeCompanionMenu();
    notifications?.close();
    globalShortcut.unregisterAll();
    void Promise.allSettled([
      controller.close(),
      collector?.close(),
      backend?.close(),
    ]).then((results) => {
      clearTimeout(deadline);
      const failures = results.filter((result) => result.status === "rejected");
      for (const failure of failures) console.error(failure.reason);
      windows?.destroy();
      tray?.destroy();
      app.off("before-quit", beforeQuit);
      if (failures.length) app.exit(1);
      else app.quit();
    });
  };
  app.on("before-quit", beforeQuit);

  void app
    .whenReady()
    .then(async () => {
      app.setAboutPanelOptions({ applicationVersion: __STUDIO_VERSION__ });
      const directory = app.isPackaged
        ? path.join(process.resourcesPath, "remy")
        : path.resolve(here, "../../assets/remy");
      const assets = await loadAssets(directory);
      protocol.handle("reme-assets", async (request) => {
        const url = new URL(request.url);
        const file =
          url.hostname === "remy" ? assets.files.get(url.pathname) : undefined;
        if (!file) return new Response("Not found", { status: 404 });
        try {
          return new Response(new Uint8Array(await readFile(file)), {
            headers: {
              "Content-Type": "image/png",
              "Access-Control-Allow-Origin": "*",
              "Cache-Control": "public, max-age=3600",
            },
          });
        } catch {
          return new Response("Not found", { status: 404 });
        }
      });
      const storage = new Storage(
        path.join(app.getPath("userData"), "desktop"),
      );
      await storage.load();
      language = storage.settings.language;
      nativeTheme.themeSource = storage.settings.theme;
      if (process.env.REME_DESKTOP_API_URL)
        storage.profile.useStartupEndpoint(process.env.REME_DESKTOP_API_URL);
      if (quitting) return;
      const bundle = app.isPackaged
        ? path.join(process.resourcesPath, "backend")
        : path.resolve(here, "../../backend.noindex");
      backend = new DesktopBackend(
        bundle,
        path.join(storage.directory, "backend"),
        !storage.profile.localBackend &&
          storage.settings.connectionMode === "local"
          ? storage.settings.endpoint
          : storage.profile.localEndpoint,
        storage.localBackend,
        (error) => controller?.reportSettingsError(error),
      );
      collector = new DesktopCollector(bundle, () => {
        const state = controller?.state;
        if (quitting || !state?.collector) return;
        state.collector = { ...state.collector, phase: collector!.phase };
        state.revision++;
        windows?.update(state);
      });
      function syncCollector() {
        const state = controller!.state;
        const info = state.clientInfo;
        if (
          quitting ||
          !state.settings.connectionMode ||
          state.settings.connectionMode === "local" ||
          !info
        ) {
          collector!.configure(null);
          state.collector = undefined;
          return;
        }
        const endpoint = state.settings.endpoint;
        const scope = storage.scope(endpoint, info.workspace_dir);
        const available =
          info.accept_resource_uploads === true &&
          info.jobs.includes("manage_connector");
        const sources = available
          ? storage.profile.getDialogueSources(scope)
          : [];
        collector!.configure(
          sources.length
            ? {
                endpoint,
                workspace: path.join(storage.directory, "collectors", scope),
                remoteWorkspace: info.workspace_dir,
                sources,
                ...controller!.connectionCredentials,
              }
            : null,
        );
        state.collector = {
          scope,
          sources,
          available,
          phase: collector!.phase,
        };
      }
      const locationSource = desktopLocation(
        app.isPackaged
          ? path.join(process.resourcesPath, "location")
          : path.resolve(here, "../../location.noindex"),
      );
      controller = new ClientController(
        storage,
        (state) => {
          language = state.settings.language;
          if (nativeTheme.themeSource !== state.settings.theme)
            nativeTheme.themeSource = state.settings.theme;
          syncCollector();
          windows?.update(state);
          refreshTray();
        },
        new BehaviorController(assets.manifest),
        {
          status: () => notifications?.status() ?? "unavailable",
          show: (notice, done) =>
            notifications ? notifications.show(notice, done) : done(false),
        },
        (command) => windows?.command(command),
        backend.fetch,
        locationSource,
      );
      powerMonitor.on("suspend", () => controller?.location?.visible(false));
      powerMonitor.on("resume", () => controller?.location?.visible(true));
      windows = new DesktopWindows(
        storage,
        {
          preload: path.join(here, "../preload/index.cjs"),
          renderer: path.join(here, "../renderer/index.html"),
          icon: studioIconPath,
        },
        (visible) => controller!.setChatVisible(visible),
        (focused) => controller!.setChatFocused(focused),
        (visible) => {
          if (quitting) return;
          if (!visible) closeCompanionMenu();
          controller!.setCompanionVisible(visible);
          refreshTray();
        },
      );
      controller.setCompanionVisible(windows.companionVisible);
      const canCapture = () =>
        !quitting &&
        windows!.chat.isVisible() &&
        controller!.state.speech.capture?.phase === "starting";
      const permissionSession = windows.chat.webContents.session;
      permissionSession.setPermissionCheckHandler(
        (contents, permission, _origin, details) =>
          permission === "media" &&
          contents?.id === windows!.chat.webContents.id &&
          details.isMainFrame === true &&
          details.mediaType === "audio" &&
          canCapture(),
      );
      permissionSession.setPermissionRequestHandler(
        (contents, permission, callback, details) => {
          const media = details as Electron.MediaAccessPermissionRequest;
          callback(
            permission === "media" &&
              contents.id === windows!.chat.webContents.id &&
              media.isMainFrame === true &&
              media.requestingUrl === contents.getURL() &&
              media.mediaTypes?.length === 1 &&
              media.mediaTypes[0] === "audio" &&
              canCapture(),
          );
        },
      );
      windows.chat.webContents.on("did-start-loading", () =>
        controller!.speech.rendererReady(false),
      );
      windows.chat.webContents.on("render-process-gone", () =>
        controller!.speech.rendererReady(false),
      );
      notifications = new SystemNotifications((notice) => {
        if (controller!.openNotice(notice)) windows!.openChat();
      });
      windows.companion.webContents.on("did-start-loading", () =>
        controller!.setCompanionReady(false),
      );
      windows.companion.webContents.on("did-finish-load", () =>
        controller!.setCompanionReady(true),
      );
      windows.companion.webContents.on("render-process-gone", () =>
        controller!.setCompanionReady(false),
      );

      const validSender = (
        event: Electron.IpcMainEvent | Electron.IpcMainInvokeEvent,
      ) =>
        !quitting &&
        isTrustedSender(event, (id) => windows?.isSender(id) === true);
      const trusted = (
        event: Electron.IpcMainEvent | Electron.IpcMainInvokeEvent,
      ) => {
        if (!validSender(event)) throw new UiError("invalidSender");
      };
      const updateAvailable =
        app.isPackaged &&
        (process.platform !== "linux" || Boolean(process.env.APPIMAGE)) &&
        existsSync(path.join(process.resourcesPath, "app-update.yml"));
      if (updateAvailable) {
        nativeUpdater.once("before-quit-for-update", () => {
          // Window close normally hides the workbench and companion. Let the updater exit them.
          closeCompanionMenu();
          windows?.destroy();
        });
      }
      const updater = new DesktopUpdater(
        updateAvailable ? electronUpdater.autoUpdater : null,
        (state) => {
          const chat = windows!.chat;
          if (!chat.isDestroyed())
            chat.webContents.send(channels.updateState, state);
        },
      );
      ipcMain.handle(channels.update, (event, command: unknown) => {
        trusted(event);
        if (event.sender.id !== windows!.chat.webContents.id)
          throw new UiError("invalidSender");
        if (
          command !== "check" &&
          command !== "download" &&
          command !== "install"
        )
          throw new UiError("invalidAction");
        return updater.run(command);
      });
      ipcMain.handle(channels.bootstrap, (event) => {
        trusted(event);
        return {
          state: viewState(
            controller!.state,
            event.sender.id === windows!.companion.webContents.id,
          ),
          manifest: assets.manifest,
          layout: windows!.layout,
          platform: process.platform,
          version: __STUDIO_VERSION__,
        };
      });
      const dispatch = async (
        event: Electron.IpcMainInvokeEvent,
        action: DesktopAction,
      ): Promise<void> => {
        trusted(event);
        if (!action || typeof action.type !== "string")
          throw new UiError("invalidAction");
        switch (action.type) {
          case "speech.ready":
          case "speech.capture":
          case "speech.recording":
          case "speech.cancel":
          case "speech.report":
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            if (action.type === "speech.ready") {
              if (
                typeof action.token !== "string" ||
                !action.token ||
                action.token.length > 80
              )
                throw new UiError("invalidAction");
              controller!.speech.rendererReady(
                action.ready === true,
                action.token,
              );
            } else if (action.type === "speech.capture")
              controller!.speech.beginCapture(action.id);
            else if (action.type === "speech.recording")
              controller!.speech.recording(action.id);
            else if (action.type === "speech.cancel")
              controller!.speech.cancelCapture(action.id);
            else if (
              Number.isSafeInteger(action.id) &&
              ["started", "ended", "failed"].includes(action.status)
            )
              controller!.speech.report(action.id, action.status);
            return;
          case "speech.speak": {
            if (
              action.sessionId === controller!.model.sessionId &&
              controller!.state.selectedAgentName !== "Remy"
            )
              controller!.selectAgent("Remy");
            if (action.sessionId !== controller!.state.sessionId)
              throw new UiError("sessionUnavailable");
            controller!.speakMessage(action.messageId);
            return;
          }
          case "speech.stop":
            controller!.speech.cancel();
            return;
          case "speech.retry":
            controller!.speech.retry();
            return;
          case "speech.clearError":
            controller!.speech.clearError();
            return;
          case "playback.report":
            if (
              windows!.isCompanionSender(event.sender.id) &&
              Number.isSafeInteger(action.id) &&
              ["started", "ended", "failed"].includes(action.status)
            )
              controller!.reportPlayback(action.id, action.status);
            return;
          case "bubble.shown":
            if (
              windows!.isCompanionSender(event.sender.id) &&
              typeof action.sessionId === "string" &&
              typeof action.id === "string" &&
              Number.isSafeInteger(action.presentationId)
            )
              controller!.bubbleShown(
                action.sessionId,
                action.id,
                action.presentationId,
              );
            return;
          case "interaction":
            controller!.interact();
            return;
          case "companion.menu": {
            if (!windows!.isCompanionSender(event.sender.id))
              throw new UiError("menuFromCharacter");
            closeCompanionMenu();
            companionMenu = desktopMenu(
              controller!,
              windows!,
              assets.manifest,
              () => app.quit(),
              refreshTray,
              backend!.owned,
            );
            controller!.setMenuOpen(true);
            const menu = companionMenu;
            try {
              menu.popup({
                window: windows!.companion,
                callback: () => {
                  if (companionMenu !== menu) return;
                  companionMenu = undefined;
                  controller!.setMenuOpen(false);
                },
              });
            } catch (error) {
              closeCompanionMenu();
              throw error;
            }
            return;
          }
          case "companion.menu.close":
            if (event.sender.id !== windows!.companion.webContents.id)
              throw new UiError("invalidSender");
            closeCompanionMenu();
            return;
          case "settings.open":
            windows!.openSettings();
            return;
          case "animation.play":
            if (
              !assets.manifest.animations.some(
                (clip) => clip.id === action.clip,
              )
            )
              throw new UiError("invalidAction");
            if (
              controller!.state.status === "active" ||
              controller!.state.pending?.streaming
            )
              throw new UiError("busy");
            controller!.preview(action.clip);
            return;
          case "app.quit":
            app.quit();
            return;
          case "chat.open":
          case "chat.close": {
            const visible = action.type === "chat.open";
            const target =
              action.type === "chat.open" ? action.target : undefined;
            if (visible) {
              if (
                event.sender.id === windows!.companion.webContents.id &&
                !target
              )
                controller!.preview("happy");
              windows!.openChat();
            } else windows!.closeChat();
            if (target) controller!.openItem(target);
            controller!.setChatVisible(visible);
            return;
          }
          case "item.action": {
            validateItemTarget(action.target);
            if (event.sender.id !== windows!.chat.webContents.id) {
              const bubble = controller!.state.surface;
              if (
                action.action !== "open" &&
                (action.action !== "explain" ||
                  bubble?.kind !== "message" ||
                  bubble.message.source !== "proactive" ||
                  bubble.target.kind !== action.target.kind ||
                  bubble.target.id !== action.target.id ||
                  (bubble.target.kind === "mail" &&
                    action.target.kind === "mail" &&
                    bubble.target.agentName !== action.target.agentName))
              )
                throw new UiError("invalidSender");
            }
            switch (action.action) {
              case "open":
                controller!.openItem(action.target);
                windows!.openChat();
                return;
              case "remind":
                if (await controller!.remind(action.target))
                  windows!.showCompanion();
                return;
              case "explain":
                windows!.openChat();
                return controller!.explain(action.target);
              case "copy":
                clipboard.writeText(
                  (await controller!.item(action.target)).content,
                );
                return;
              default:
                throw new UiError("invalidAction");
            }
          }
          case "location.update":
            if (
              event.sender.id !== windows!.chat.webContents.id ||
              !controller!.location
            )
              throw new UiError("invalidSender");
            return controller!.location.configure(action.scope, action);
          case "chat.send":
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            if (typeof action.query !== "string")
              throw new UiError("textRequired");
            return controller!.send(action.query);
          case "chat.stop":
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            return controller!.stopReply();
          case "page.select":
            if (
              event.sender.id !== windows!.chat.webContents.id ||
              !WORKBENCH_PAGES.includes(action.page)
            )
              throw new UiError("invalidAction");
            controller!.selectPage(action.page);
            return;
          case "remy.conversation":
            if (
              event.sender.id !== windows!.chat.webContents.id ||
              typeof action.visible !== "boolean"
            )
              throw new UiError("invalidAction");
            controller!.setRemyConversationVisible(action.visible);
            return;
          case "window.minimize":
            windows!.chat.minimize();
            return;
          case "window.maximize":
            if (windows!.chat.isMaximized()) windows!.chat.unmaximize();
            else windows!.chat.maximize();
            return;
          case "companion.reset":
            windows!.resetPosition();
            return;
          case "companion.visibility":
            windows!.setCompanionVisibility(action.visible);
            return;
          case "agent.select":
            if (
              event.sender.id !== windows!.chat.webContents.id ||
              (action.agentName !== null &&
                typeof action.agentName !== "string")
            )
              throw new UiError("invalidAction");
            controller!.selectAgent(action.agentName);
            return;
          case "task.session.latest":
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            controller!.selectLatestTaskSession();
            return;
          case "agent.reveal": {
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            const agent = controller!.state.agents?.find(
              (item) => item.agent_name === action.agentName,
            );
            const workspace = controller!.state.clientInfo?.workspace_dir;
            if (!agent || agent.agent_type === "chat" || !workspace)
              throw new UiError("invalidAction");
            if (controller!.state.settings.connectionMode !== "local") {
              if (!agent.task_path)
                throw new UiError("invalidWorkspaceRequest");
              await controller!.openDocument(agent.task_path);
              return;
            }
            const root = await realpath(workspace);
            const directory = await realpath(
              path.resolve(root, agent.directory),
            );
            const relative = path.relative(root, directory);
            if (
              !relative ||
              relative === ".." ||
              relative.startsWith(`..${path.sep}`) ||
              path.isAbsolute(relative) ||
              !(await stat(directory)).isDirectory()
            )
              throw new UiError("invalidWorkspaceRequest");
            const error = await shell.openPath(directory);
            if (error) throw new Error(error);
            return;
          }
          case "session.new":
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            return controller!.newSession(action.expectedSessionId);
          case "messages.read":
            if (
              event.sender.id !== windows!.chat.webContents.id ||
              typeof action.sessionId !== "string" ||
              !Array.isArray(action.ids) ||
              !action.ids.every((id) => typeof id === "string")
            )
              throw new UiError("invalidRead");
            controller!.markRead(action.sessionId, action.ids);
            return;
          case "items.read":
            if (
              event.sender.id !== windows!.chat.webContents.id &&
              !windows!.isCompanionSender(event.sender.id)
            )
              throw new UiError("invalidSender");
            return controller!.markAllRead();
          case "bubble.dismiss":
            controller!.bubbleAction(action.id, "dismiss");
            return;
          case "bubble.snooze":
            controller!.bubbleAction(action.id, "snooze");
            return;
          case "bubble.pause":
            controller!.bubbleAction(
              action.id,
              "pause",
              action.paused === true,
            );
            return;
          case "collector.source": {
            const state = controller!.state;
            if (
              event.sender.id !== windows!.chat.webContents.id ||
              state.connection !== "connected" ||
              !state.collector?.available ||
              action.scope !== state.collector.scope ||
              !dialogueSources.includes(action.source) ||
              typeof action.enabled !== "boolean"
            )
              throw new UiError("invalidAction");
            await storage.profile.setDialogueSource(
              action.scope,
              action.source,
              action.enabled,
            );
            syncCollector();
            state.settingsRevision = storage.profile.revision;
            state.revision++;
            windows!.update(state);
            return;
          }
          case "connection.retry":
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            return controller!.reconnect();
          case "settings.reset":
          case "settings.reload": {
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            const previous = storage.settings;
            if (action.type === "settings.reset")
              await backend!.reset(
                () => controller!.resetSettings(action.revision),
                storage.profile.defaults.endpoint,
              );
            else await controller!.refreshSettings();
            if (!quitting) windows!.restorePlacement(previous);
            return;
          }
          case "connection.forget":
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            return controller!.forgetConnection(action.endpoint);
          case "connection.edit":
          case "connection.add":
          case "connection.connect":
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            return controller!.updateConnection(action);
          case "settings.update":
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            return controller!.settings({
              ...(action.theme !== undefined ? { theme: action.theme } : {}),
              ...(action.transparentBackground !== undefined
                ? { transparentBackground: action.transparentBackground }
                : {}),
              ...(action.language !== undefined
                ? { language: action.language }
                : {}),
              ...(action.scale !== undefined ? { scale: action.scale } : {}),
              ...(action.activityLevel !== undefined
                ? { activityLevel: action.activityLevel }
                : {}),
              ...(action.sleepMinutes !== undefined
                ? { sleepMinutes: action.sleepMinutes }
                : {}),
              ...(action.quietUntil !== undefined
                ? { quietUntil: action.quietUntil }
                : {}),
              ...(action.notifications !== undefined
                ? { notifications: action.notifications }
                : {}),
              ...(action.companionReminders !== undefined
                ? { companionReminders: action.companionReminders }
                : {}),
              ...(action.voiceAutoSend !== undefined
                ? { voiceAutoSend: action.voiceAutoSend }
                : {}),
              ...(action.voiceEnabled !== undefined
                ? { voiceEnabled: action.voiceEnabled }
                : {}),
              ...(action.voiceReplies !== undefined
                ? { voiceReplies: action.voiceReplies }
                : {}),
              ...(action.voiceReminders !== undefined
                ? { voiceReminders: action.voiceReminders }
                : {}),
              ...(action.voiceVolume !== undefined
                ? { voiceVolume: action.voiceVolume }
                : {}),
            });
          case "clipboard.copy":
            if (event.sender.id !== windows!.chat.webContents.id)
              throw new UiError("invalidSender");
            if (typeof action.text !== "string")
              throw new UiError("invalidAction");
            clipboard.writeText(action.text);
            return;
          case "document.open":
          case "link.open": {
            const href =
              action.type === "document.open" ? action.path : action.url;
            if (typeof href !== "string" || href.length > 8192)
              throw new UiError("invalidAction");
            if (action.type === "link.open" && /^https?:\/\//i.test(href)) {
              const url = new URL(href);
              if (url.username || url.password)
                throw new UiError("invalidAction");
              await shell.openExternal(url.toString());
            } else {
              const target =
                action.type === "document.open"
                  ? href
                  : resolveWorkspaceLink(
                      href,
                      action.sourcePath,
                      controller!.state.clientInfo?.workspace_dir,
                    );
              if (!target) throw new UiError("invalidWorkspaceRequest");
              if (!(await controller!.openDocument(target))) return;
              windows!.openChat();
              controller!.setChatVisible(true);
            }
            return;
          }
          default:
            throw new UiError("unknownAction");
        }
      };
      ipcMain.handle(channels.action, async (event, action: DesktopAction) => {
        try {
          await dispatch(event, action);
          return null;
        } catch (error) {
          return serializeError(error);
        }
      });
      ipcMain.handle(channels.chooseWorkspace, async (event) => {
        trusted(event);
        if (event.sender.id !== windows!.chat.webContents.id)
          throw new UiError("invalidSender");
        const choice = await dialog.showOpenDialog(windows!.chat, {
          title: translate(
            controller!.state.settings.language,
            "chooseWorkspaceFolder",
          ),
          properties: ["openDirectory", "createDirectory"],
        });
        return choice.canceled ? undefined : choice.filePaths[0];
      });
      ipcMain.handle(channels.workspace, async (event, request) => {
        try {
          trusted(event);
          if (event.sender.id !== windows!.chat.webContents.id)
            throw new UiError("invalidSender");
          const invoke = () => controller!.workspace(request);
          if (
            request?.type !== "backend" ||
            !backend!.owns(controller!.state.settings.endpoint)
          )
            return await invoke();
          if (request.action === "restart_service")
            return await backend!.restart(request, (next) =>
              controller!.workspace(next),
            );
          const result = await invoke();
          if (request.action === "get_launch_config") {
            const launch =
              result.answer as import("../../../client/src/backend.ts").LaunchConfig;
            launch.metadata.desktop_owned = true;
            launch.metadata.desktop_setup =
              launch.answer.cli_args.workspace_dir === setupWorkspace;
            if (launch.metadata.desktop_setup)
              launch.answer.cli_args.workspace_dir = backend!.workspace;
          }
          return result;
        } catch (error) {
          return { error: serializeError(error) };
        }
      });
      ipcMain.handle(channels.transcribe, async (event, request) => {
        try {
          trusted(event);
          if (
            event.sender.id !== windows!.chat.webContents.id ||
            !request ||
            typeof request.id !== "string"
          )
            throw new UiError("invalidSender");
          return {
            text: await controller!.speech.transcribe(
              request.id,
              request.audio,
            ),
          };
        } catch (error) {
          if (!(error instanceof UiError && error.key === "speechCancelled"))
            console.warn("Voice transcription failed:", error);
          return { error: serializeError(error) };
        }
      });
      ipcMain.on(channels.pointer, (event, interactive) => {
        if (!validSender(event)) return;
        if (event.sender.id === windows!.companion.webContents.id)
          windows!.pointer(interactive === true);
      });
      ipcMain.on(channels.drag, (event, phase) => {
        if (!validSender(event)) return;
        if (
          ["start", "move", "end"].includes(phase) &&
          windows!.drag(phase, event.sender.id)
        ) {
          controller!.drag(phase);
        }
      });

      let trayIcon: Electron.NativeImage;
      if (process.platform === "darwin") {
        app.dock?.setIcon(macIconPath);
        const [standard, retina] = await Promise.all([
          readFile(trayTemplatePath),
          readFile(trayTemplateRetinaPath),
        ]);
        trayIcon = nativeImage.createFromBuffer(standard);
        trayIcon.addRepresentation({ scaleFactor: 2, buffer: retina });
        trayIcon.setTemplateImage(true);
      } else {
        trayIcon = nativeImage
          .createFromPath(studioIconPath)
          .resize({ width: 20, height: 20 });
      }
      if (quitting) return;
      tray = new Tray(trayIcon);
      const refreshSettingsMenu = macSettingsMenu(
        windows!,
        storage.settings.language,
      );
      const menu = () =>
        desktopMenu(
          controller!,
          windows!,
          assets.manifest,
          () => app.quit(),
          refreshTray,
          backend!.owned,
        );
      let menuState = "";
      refreshTray = () => {
        if (
          quitting ||
          !windows ||
          windows.companion.isDestroyed() ||
          !tray ||
          tray.isDestroyed()
        )
          return;
        const state = controller!.state;
        const next = JSON.stringify([
          state.unread,
          state.settings.language,
          state.settings.scale,
          state.settings.notifications,
          state.settings.voiceEnabled,
          state.speech.tts,
          Boolean(state.speech.playback || state.speech.capture),
          state.settings.quietUntil > Date.now(),
          state.status,
          backend!.owned,
          Boolean(state.pending?.streaming),
          windows!.companionVisible,
        ]);
        if (next !== menuState) {
          menuState = next;
          refreshSettingsMenu?.(state.settings.language);
          tray!.setContextMenu(menu());
          tray!.setToolTip(translate(state.settings.language, "trayTooltip"));
        }
      };
      refreshTray();
      tray.on("click", () => windows!.openChat());
      globalShortcut.register("CommandOrControl+Shift+Space", () =>
        windows!.openChat(),
      );
      controller.start(Boolean(storage.settings.connectionMode));
      if (storage.profile.connectionError)
        controller.reportSettingsError(storage.profile.connectionError);
      mkdirSync(storage.directory, { recursive: true });
      let timer: ReturnType<typeof setTimeout>;
      const watcher = watch(storage.directory, (_, name) => {
        if (name && name !== "settings.json") return;
        clearTimeout(timer);
        timer = setTimeout(async () => {
          const previous = storage.settings;
          try {
            await controller!.refreshSettings();
          } catch (error) {
            controller!.reportSettingsError(error);
          }
          if (!quitting) windows?.restorePlacement(previous);
        }, 120);
      });
      watcher.on("error", (error) => controller!.reportSettingsError(error));
      stopSettingsWatch = () => {
        clearTimeout(timer);
        watcher.close();
      };
      windows.openChat();
    })
    .catch((error) => {
      console.error(error);
      dialog.showErrorBox(
        translate(language, "startupFailed"),
        errorText(error, language),
      );
      app.quit();
    });
}
