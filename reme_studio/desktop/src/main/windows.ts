import { app, BrowserWindow, screen, nativeTheme } from "electron";
import { companionPlacement, workspacePlacement } from "./placement.ts";
import { StateUpdates } from "./view-state.ts";
import { channels } from "../protocol.ts";
import type {
  StudioCommand,
  StudioState,
} from "../../../client/src/protocol.ts";
import type { WindowLayout } from "../protocol.ts";
import type { Storage } from "./storage.ts";

export class DesktopWindows {
  readonly companion: BrowserWindow;
  readonly chat: BrowserWindow;
  layout: WindowLayout;
  private anchor: { x: number; y: number };
  private visible: boolean;
  private dragging: {
    cursor: { x: number; y: number };
    anchor: { x: number; y: number };
    moved: boolean;
  } | null = null;
  private state: StudioState | null = null;
  private disposed = false;
  private readonly companionUpdates = new StateUpdates(true);
  private readonly chatUpdates = new StateUpdates(false);
  private companionBounds = "";
  private restoredBounds?: Electron.Rectangle;

  constructor(
    readonly storage: Storage,
    private readonly paths: { preload: string; renderer: string; icon: string },
    private readonly onVisibility: (visible: boolean) => void,
    onFocus: (focused: boolean) => void,
    private readonly onCompanionVisibility: (visible: boolean) => void,
  ) {
    this.visible = storage.settings.companionVisible !== false;
    const area = screen.getPrimaryDisplay().workArea;
    this.anchor = storage.settings.anchor ?? {
      x: area.x + area.width - 110,
      y: area.y + area.height - 24,
    };
    const display = screen.getDisplayNearestPoint(this.anchor);
    this.layout = {
      ...companionPlacement(
        this.anchor,
        storage.settings.scale,
        null,
        display.workArea,
      ).layout,
      visible: this.visible,
    };
    const webPreferences = {
      preload: paths.preload,
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      autoplayPolicy: "no-user-gesture-required" as const,
    };
    this.companion = new BrowserWindow({
      width: 204,
      height: 204,
      show: false,
      frame: false,
      transparent: true,
      hasShadow: false,
      resizable: false,
      maximizable: false,
      fullscreenable: false,
      skipTaskbar: true,
      focusable: false,
      acceptFirstMouse: true,
      alwaysOnTop: true,
      type: process.platform === "darwin" ? "panel" : undefined,
      webPreferences,
    });
    this.chat = new BrowserWindow({
      ...workspacePlacement(
        display.workArea,
        display.bounds,
        storage.settings.windowBounds,
      ),
      minWidth: Math.min(900, display.workArea.width),
      minHeight: Math.min(560, display.workArea.height),
      show: false,
      frame: process.platform === "darwin",
      titleBarStyle: process.platform === "darwin" ? "hiddenInset" : undefined,
      trafficLightPosition:
        process.platform === "darwin" ? { x: 20, y: 22 } : undefined,
      transparent: process.platform === "darwin",
      backgroundColor: process.platform === "darwin" ? "#00000000" : "#f9f9f9",
      visualEffectState: "followWindow",
      title: app.getName(),
      icon: paths.icon,
      // This renderer also plays audio while the workspace is hidden.
      webPreferences: { ...webPreferences, backgroundThrottling: false },
    });
    if (process.platform === "darwin") {
      // The optional native material owns no tasks; its views are owned by NSWindow.
      this.chat.webContents.once("did-finish-load", async () => {
        if (this.disposed || nativeTheme.prefersReducedTransparency) return;
        try {
          const { default: glass } = await import("electron-liquid-glass");
          if (
            !this.disposed &&
            glass.isGlassSupported() &&
            glass.addView(this.chat.getNativeWindowHandle(), {
              cornerRadius: 18,
            }) >= 0
          ) {
            return;
          }
        } catch {
          /* Built-in vibrancy remains available without the native addon. */
        }
        if (!this.disposed) this.chat.setVibrancy("sidebar");
      });
    }
    const rememberBounds = () => {
      if (
        this.disposed ||
        this.chat.isMinimized() ||
        this.chat.isMaximized() ||
        this.chat.isFullScreen()
      )
        return;
      const bounds = this.chat.getBounds();
      if (JSON.stringify(bounds) === JSON.stringify(this.restoredBounds))
        return;
      this.restoredBounds = undefined;
      storage.rememberWindow({ windowBounds: bounds });
    };
    this.chat.on("move", rememberBounds);
    this.chat.on("resize", rememberBounds);
    for (const window of [this.companion, this.chat]) {
      if (process.platform !== "darwin") window.setMenu(null);
      window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
      window.webContents.on("will-navigate", (event) => event.preventDefault());
      window.on("close", (event) => {
        if (!this.disposed) {
          event.preventDefault();
          if (window === this.companion) this.hideCompanion();
          else this.closeChat();
        }
      });
      const view = window === this.chat ? "chat" : "companion";
      if (process.env.ELECTRON_RENDERER_URL)
        void window.loadURL(
          `${process.env.ELECTRON_RENDERER_URL}?view=${view}`,
        );
      else void window.loadFile(this.paths.renderer, { query: { view } });
    }
    this.companion.setIgnoreMouseEvents(true, { forward: true });
    if (process.platform === "darwin")
      this.companion.setVisibleOnAllWorkspaces(true, {
        visibleOnFullScreen: true,
        // Keep the app in the Dock while the panel joins fullscreen spaces.
        skipTransformProcessType: true,
      });
    this.companion.once("ready-to-show", this.reposition);
    const updateVisibility = () => {
      const visible = this.chat.isVisible() && !this.chat.isMinimized();
      if (this.state?.chatVisible !== visible) this.onVisibility(visible);
    };
    this.chat.on("show", updateVisibility);
    this.chat.on("hide", updateVisibility);
    this.chat.on("minimize", updateVisibility);
    this.chat.on("restore", updateVisibility);
    this.chat.on("focus", () => onFocus(true));
    this.chat.on("blur", () => {
      this.chat.webContents.setIgnoreMenuShortcuts(false);
      onFocus(false);
    });
    this.chat.webContents.on("before-input-event", (_event, input) => {
      const modifier =
        input.control || (process.platform === "darwin" && input.meta);
      // Suppress Reload while leaving keydown/keyup available to the audio host.
      this.chat.webContents.setIgnoreMenuShortcuts(
        input.type === "keyDown" &&
          input.code === "KeyR" &&
          modifier &&
          !input.alt &&
          !input.shift &&
          (this.state?.activePage === "remy" ||
            this.state?.activePage === "tasks"),
      );
    });
    screen.on("display-removed", this.reposition);
    screen.on("display-added", this.reposition);
    screen.on("display-metrics-changed", this.reposition);
  }

  isSender(id: number): boolean {
    return (
      !this.disposed &&
      [this.companion, this.chat].some((window) => window.webContents.id === id)
    );
  }

  get companionVisible(): boolean {
    return this.visible;
  }

  isCompanionSender(id: number): boolean {
    return this.visible && id === this.companion.webContents.id;
  }

  restorePlacement(previous: StudioState["settings"]) {
    const next = this.storage.settings;
    const display = screen.getDisplayMatching(this.chat.getBounds());
    if (
      JSON.stringify(previous.windowBounds) !==
      JSON.stringify(next.windowBounds)
    ) {
      this.restoredBounds = workspacePlacement(
        display.workArea,
        display.bounds,
        next.windowBounds,
      );
      this.chat.setBounds(this.restoredBounds);
    }
    if (JSON.stringify(previous.anchor) !== JSON.stringify(next.anchor)) {
      const area = display.workArea;
      this.anchor = next.anchor ?? {
        x: area.x + area.width - 110,
        y: area.y + area.height - 24,
      };
      this.reposition();
    }
    if (previous.companionVisible !== next.companionVisible) {
      if (next.companionVisible) this.showCompanion();
      else this.hideCompanion();
    }
  }

  update(state: StudioState): void {
    this.state = state;
    this.reposition();
    for (const [window, updates] of [
      [this.companion, this.companionUpdates],
      [this.chat, this.chatUpdates],
    ] as const) {
      const patch = updates.update(state);
      if (patch && !window.isDestroyed())
        window.webContents.send(channels.state, patch);
    }
  }

  private reposition = (): void => {
    if (this.disposed) return;
    const area = screen.getDisplayNearestPoint(this.anchor).workArea;
    const placement = companionPlacement(
      this.anchor,
      this.storage.settings.scale,
      this.state?.surface?.kind ?? null,
      area,
    );
    this.anchor = placement.anchor;
    const encoded = JSON.stringify(placement.bounds);
    if (encoded !== this.companionBounds) {
      this.companionBounds = encoded;
      this.companion.setBounds(placement.bounds, false);
    }
    const layout = { ...placement.layout, visible: this.visible };
    if (JSON.stringify(this.layout) !== JSON.stringify(layout)) {
      const visibilityChanged = this.layout.visible !== layout.visible;
      this.layout = layout;
      this.companion.webContents.send(channels.layout, this.layout);
      if (visibilityChanged)
        this.chat.webContents.send(channels.layout, this.layout);
    }
    if (this.visible && !this.companion.isVisible())
      this.companion.showInactive();
    else if (!this.visible && this.companion.isVisible()) this.companion.hide();
  };

  openChat(): void {
    if (this.chat.isMinimized()) this.chat.restore();
    if (!this.chat.isMaximized() && !this.chat.isFullScreen()) {
      const bounds = this.chat.getBounds();
      const display = screen.getDisplayMatching(bounds);
      this.chat.setBounds(
        workspacePlacement(display.workArea, display.bounds, bounds),
      );
    }
    this.chat.show();
    if (process.platform === "darwin") app.focus({ steal: true });
    this.chat.focus();
  }

  closeChat(): void {
    this.chat.hide();
  }

  openSettings(): void {
    this.openChat();
    this.command({ type: "settings.open" });
  }
  showCompanion(): void {
    if (this.visible) return;
    this.visible = true;
    this.reposition();
    this.onCompanionVisibility(true);
  }
  hideCompanion(): void {
    if (!this.visible) return;
    this.visible = false;
    this.reposition();
    this.onCompanionVisibility(false);
  }

  setCompanionVisibility(visible: boolean): void {
    this.storage.rememberWindow({ companionVisible: visible });
    if (visible) this.showCompanion();
    else this.hideCompanion();
  }

  command(command: StudioCommand): void {
    if (!this.chat.isDestroyed())
      this.chat.webContents.send(channels.command, command);
  }

  resetPosition(): void {
    const area = screen.getDisplayNearestPoint(this.anchor).workArea;
    this.anchor = {
      x: area.x + area.width - 110,
      y: area.y + area.height - 24,
    };
    this.reposition();
    this.storage.rememberWindow({ anchor: { ...this.anchor } });
    this.showCompanion();
  }

  pointer(interactive: boolean): void {
    if (!this.disposed)
      this.companion.setIgnoreMouseEvents(!interactive && !this.dragging, {
        forward: true,
      });
  }

  drag(phase: "start" | "move" | "end", sender: number): boolean {
    if (
      sender !== this.companion.webContents.id ||
      (phase === "start" ? !this.visible : !this.dragging)
    )
      return false;
    if (phase === "start") {
      this.dragging = {
        cursor: screen.getCursorScreenPoint(),
        anchor: { ...this.anchor },
        moved: false,
      };
      this.companion.setIgnoreMouseEvents(false);
    } else if (this.dragging) {
      if (phase === "move") this.dragging.moved = true;
      if (this.dragging.moved) {
        const cursor = screen.getCursorScreenPoint();
        this.anchor = {
          x: this.dragging.anchor.x + cursor.x - this.dragging.cursor.x,
          y: this.dragging.anchor.y + cursor.y - this.dragging.cursor.y,
        };
        this.reposition();
      }
      if (phase === "end") {
        this.dragging = null;
        this.storage.rememberWindow({ anchor: { ...this.anchor } });
      }
    }
    return true;
  }

  destroy(): void {
    if (this.disposed) return;
    this.disposed = true;
    screen.removeListener("display-removed", this.reposition);
    screen.removeListener("display-added", this.reposition);
    screen.removeListener("display-metrics-changed", this.reposition);
    if (!this.companion.isDestroyed()) this.companion.destroy();
    if (!this.chat.isDestroyed()) this.chat.destroy();
  }
}
