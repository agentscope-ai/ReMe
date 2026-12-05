import { ClientController } from "./controller.ts";
import { serializeError, UiError } from "./i18n.ts";
import { resolveWorkspaceLink } from "./links.ts";
import type {
  StudioAction,
  StudioApi,
  StudioCommand,
  StudioState,
  Presentation,
  Receipt,
  Settings,
} from "./protocol.ts";
import { defaultSettings, type ClientStorage } from "./settings.ts";

import { SettingsProfile, type SettingsBackend } from "./settings-profile.ts";
import { IndexedSettings } from "./indexed-settings.ts";
import { browserLocation, type LocationSource } from "./location.ts";

function read<T>(key: string, fallback: T): T {
  try {
    return JSON.parse(localStorage.getItem(key) ?? "null") ?? fallback;
  } catch {
    return fallback;
  }
}

const presentationsKey = "reme:presentations";
const defaultReceipt: Receipt = { userRead: false, presented: false };

function applyChanges<T extends object>(
  stored: Partial<T>,
  previous: Partial<T>,
  current: T,
): boolean {
  let changed = false;
  for (const key of Object.keys({ ...previous, ...current }) as (keyof T)[]) {
    if (Object.is(previous[key], current[key])) continue;
    if (current[key] === undefined) delete stored[key];
    else stored[key] = current[key];
    changed = true;
  }
  return changed;
}

export class BrowserStorage implements ClientStorage {
  readonly profile: SettingsProfile;
  get settings() {
    return this.profile.settings;
  }
  private savedPresentations = read<Record<string, Presentation>>(
    presentationsKey,
    {},
  );
  private readonly presentations = structuredClone(this.savedPresentations);
  private dirty = false;

  constructor(
    defaultEndpoint = defaultSettings.endpoint,
    language = defaultSettings.language,
    backend: SettingsBackend = new IndexedSettings(),
    remoteOnly = false,
  ) {
    this.profile = new SettingsProfile(
      backend,
      { ...defaultSettings, endpoint: defaultEndpoint, language },
      false,
      remoteOnly,
    );
  }

  async load() {
    await this.profile.load();
  }

  scope(endpoint: string, workspace: string): string {
    return JSON.stringify([endpoint, workspace]);
  }

  presentation(key: string): Presentation {
    return (this.presentations[key] ??= {
      initialized: false,
      receipts: {},
    });
  }

  changed(): void {
    this.dirty = true;
  }

  async flush(): Promise<void> {
    if (!this.dirty) return;
    const locks = globalThis.navigator?.locks;
    if (locks) await locks.request("reme:storage", () => this.persist());
    else this.persist();
  }

  private persist(): void {
    if (!this.dirty) return;
    const stored = read<Record<string, Presentation>>(presentationsKey, {});
    let changed = false;
    for (const [key, current] of Object.entries(this.presentations)) {
      const previous = this.savedPresentations[key];
      const target = (stored[key] ??= { initialized: false, receipts: {} });
      if (current.initialized !== (previous?.initialized ?? false)) {
        target.initialized = current.initialized;
        changed = true;
      }
      for (const [id, receipt] of Object.entries(current.receipts)) {
        const saved = previous?.receipts[id] ?? defaultReceipt;
        const existing = target.receipts[id];
        const merged = existing ?? { ...defaultReceipt };
        if (applyChanges(merged, saved, receipt) || !existing) {
          target.receipts[id] = merged;
          changed = true;
        }
      }
    }
    if (changed) {
      localStorage.setItem(presentationsKey, JSON.stringify(stored));
      this.savedPresentations = structuredClone(this.presentations);
    }
    this.dirty = false;
  }
}

export class BrowserHost implements StudioApi {
  private readonly controller: ClientController;
  private readonly listeners = new Set<() => void>();
  private readonly commands = new Set<(command: StudioCommand) => void>();
  private state: StudioState;

  constructor(
    private readonly options: {
      settingsBackend?: SettingsBackend;
      defaultEndpoint?: string;
      discoverDefault?: boolean;
      remoteOnly?: boolean;
      systemNotifications?: false;
      defaultLanguage?: Settings["language"];
      fetchRequest?: typeof fetch;
      openExternal?: (url: string) => Promise<void>;
      locationSource?: LocationSource;
    } = {},
  ) {
    let notificationsSupported = true;
    const locationSource = options.locationSource ?? browserLocation();
    this.controller = new ClientController(
      new BrowserStorage(
        options.defaultEndpoint,
        options.defaultLanguage,
        options.settingsBackend,
        options.remoteOnly,
      ),
      (state) => {
        this.state = { ...state };
        for (const listener of this.listeners) listener();
      },
      undefined,
      {
        status: () => {
          if (
            !notificationsSupported ||
            options.systemNotifications === false ||
            !globalThis.isSecureContext ||
            !("Notification" in globalThis)
          )
            return "unavailable";
          switch (Notification.permission) {
            case "granted":
              return "available";
            case "denied":
              return "permissionDenied";
            default:
              return "permissionRequired";
          }
        },
        show: (notice, done) => {
          let notification: Notification;
          try {
            notification = new Notification(notice.title, {
              body: notice.body,
              tag: notice.messageId
                ? JSON.stringify([
                    notice.scope,
                    notice.sessionId,
                    notice.messageId,
                  ])
                : notice.id,
            });
          } catch (error) {
            if (error instanceof TypeError) notificationsSupported = false;
            done(false);
            return;
          }
          const result = (submitted: boolean) => {
            clearTimeout(timer);
            notification.onshow = notification.onerror = null;
            done(submitted);
          };
          const timer = setTimeout(() => result(true), 2000);
          notification.onshow = () => result(true);
          notification.onerror = () => result(false);
          notification.onclick = () => {
            if (this.controller.openNotice(notice)) window.focus();
            notification.close();
          };
        },
      },
      (command) => {
        for (const callback of this.commands) callback(command);
      },
      options.fetchRequest,
      locationSource,
    );
    this.state = { ...this.controller.state };
  }

  snapshot = (): StudioState => this.state;

  subscribe = (callback: () => void): (() => void) => {
    this.listeners.add(callback);
    return () => {
      this.listeners.delete(callback);
    };
  };

  private updateVisibility = (): void => {
    this.controller.location?.visible(!document.hidden);
    this.controller.setChatVisible(!document.hidden);
    this.controller.setChatFocused(!document.hidden && document.hasFocus());
  };

  start(): () => void {
    this.updateVisibility();
    void this.controller.initialize(this.options.discoverDefault);
    document.addEventListener("visibilitychange", this.updateVisibility);
    const refresh = () => {
      void this.controller
        .refreshSettings()
        .catch((error) => this.controller.reportSettingsError(error));
    };
    window.addEventListener("focus", refresh);
    window.addEventListener("focus", this.updateVisibility);
    window.addEventListener("online", this.updateVisibility);
    window.addEventListener("blur", this.updateVisibility);
    return () => {
      document.removeEventListener("visibilitychange", this.updateVisibility);
      window.removeEventListener("focus", refresh);
      window.removeEventListener("focus", this.updateVisibility);
      window.removeEventListener("online", this.updateVisibility);
      window.removeEventListener("blur", this.updateVisibility);
      void this.controller.close().catch(console.error);
    };
  }

  onCommand: StudioApi["onCommand"] = (callback) => {
    this.commands.add(callback);
    return () => {
      this.commands.delete(callback);
    };
  };

  workspace: StudioApi["workspace"] = async (request) => {
    try {
      return await this.controller.workspace(request);
    } catch (error) {
      return { error: serializeError(error) };
    }
  };

  transcribe: StudioApi["transcribe"] = async ({ id, audio }) => {
    try {
      return { text: await this.controller.speech.transcribe(id, audio) };
    } catch (error) {
      return { error: serializeError(error) };
    }
  };

  action: StudioApi["action"] = async (action) => {
    try {
      await this.dispatch(action);
      return null;
    } catch (error) {
      return serializeError(error);
    }
  };

  private async dispatch(action: StudioAction): Promise<void> {
    const { controller } = this;
    const { speech } = controller;
    switch (action.type) {
      case "chat.send":
        return controller.send(action.query);
      case "location.update":
        if (!controller.location) throw new UiError("invalidAction");
        return controller.location.configure(action.scope, action);
      case "chat.stop":
        return controller.stopReply();
      case "page.select":
        return controller.selectPage(action.page);
      case "remy.conversation":
        return controller.setRemyConversationVisible(action.visible);
      case "agent.select":
        return controller.selectAgent(action.agentName);
      case "task.session.latest":
        return controller.selectLatestTaskSession();
      case "session.new":
        return controller.newSession(action.expectedSessionId);
      case "messages.read":
        return controller.markRead(action.sessionId, action.ids);
      case "items.read":
        return controller.markAllRead();
      case "interaction":
        return controller.interact();
      case "speech.ready":
        return speech.rendererReady(action.ready, action.token);
      case "speech.capture":
        return speech.beginCapture(action.id);
      case "speech.recording":
        return speech.recording(action.id);
      case "speech.cancel":
        return speech.cancelCapture(action.id);
      case "speech.report":
        return speech.report(action.id, action.status);
      case "speech.clearError":
        return speech.clearError();
      case "speech.retry":
        return speech.retry();
      case "speech.stop":
        return speech.cancel();
      case "speech.speak":
        if (
          action.sessionId === controller.model.sessionId &&
          controller.state.selectedAgentName !== "Remy"
        )
          controller.selectAgent("Remy");
        if (action.sessionId !== controller.state.sessionId)
          throw new UiError("sessionUnavailable");
        return controller.speakMessage(action.messageId);
      case "settings.reset":
        return controller.resetSettings(action.revision);
      case "settings.reload":
        return controller.refreshSettings();
      case "connection.forget":
        return controller.forgetConnection(action.endpoint);
      case "connection.retry":
        return controller.reconnect();
      case "connection.connect":
      case "connection.add":
      case "connection.edit":
        return controller.updateConnection(action);
      case "settings.update": {
        const { type: _, ...update } = action;
        if (update.notifications) {
          const status = this.state.systemNotificationStatus;
          update.notifications =
            status === "available" ||
            (status === "permissionRequired" &&
              (await Notification.requestPermission()) === "granted");
        }
        return controller.settings(update);
      }
      case "document.open":
        await controller.openDocument(action.path);
        return;
      case "clipboard.copy":
        if (typeof action.text !== "string") throw new UiError("invalidAction");
        if (!navigator.clipboard) throw new UiError("documentCopyFailed");
        return navigator.clipboard.writeText(action.text);
      case "link.open":
        return this.openLink(action.url, action.sourcePath);
      case "agent.reveal": {
        const agent = controller.state.agents?.find(
          (item) => item.agent_name === action.agentName,
        );
        if (!agent?.task_path) throw new UiError("invalidWorkspaceRequest");
        await controller.openDocument(agent.task_path);
        return;
      }
      case "item.action":
        switch (action.action) {
          case "open":
            return controller.openItem(action.target);
          case "explain":
            return controller.explain(action.target);
          case "copy":
            return navigator.clipboard.writeText(
              (await controller.item(action.target)).content,
            );
          case "remind":
            throw new UiError("invalidAction");
        }
        return;
      default:
        throw new UiError("invalidAction");
    }
  }

  private async openLink(href: string, sourcePath = ""): Promise<void> {
    if (/^https?:\/\//i.test(href)) {
      const url = new URL(href);
      if (url.username || url.password) throw new UiError("invalidAction");
      if (this.options.openExternal) await this.options.openExternal(url.href);
      else window.open(url, "_blank", "noopener,noreferrer");
      return;
    }
    const path = resolveWorkspaceLink(
      href,
      sourcePath,
      this.state.clientInfo?.workspace_dir,
    );
    if (!path) throw new UiError("invalidWorkspaceRequest");
    await this.controller.openDocument(path);
  }
}
