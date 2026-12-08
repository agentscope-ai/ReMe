import { TimelineLayout } from "../timeline.tsx";
import PlatformTimeline from "./timeline.tsx";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import * as Tabs from "@radix-ui/react-tabs";
import {
  BookOpen,
  Sparkles,
  Leaf,
  Settings as SettingsIcon,
} from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import type { StudioState, StudioPage } from "../../../client/src/protocol.ts";
import { WORKBENCH_PAGES } from "../../../client/src/protocol.ts";
import { useHost } from "../host.ts";
import { useSpeechPlayback } from "../speech/playback.ts";
import AgentWorkspace from "./remy.tsx";
import Tasks from "./tasks.tsx";
import Settings from "./settings.tsx";
import BackendSetup from "../backend-setup.tsx";
import { SetupConnections } from "./connection-list.tsx";
import { BackendProvider } from "../backend-access.tsx";
import type { NavigationGuard } from "../../../client/src/backend.ts";
import Knowledge from "./knowledge.tsx";
import Notebook from "./notebook.tsx";
import { DesktopLayout } from "./titlebar.tsx";
import { NavigationProvider, useNavigationState } from "../navigation.tsx";
import {
  DesktopNavigationProvider,
  useDesktopNavigation,
} from "../desktop-navigation.tsx";

import "./workbench.css";

type WorkbenchProps = {
  state: StudioState;
  version: string;
  platform?: string;
  companionVisible?: boolean;
  railAccessory?: ReactNode;
  preview?: boolean;
};

export default function DesktopWorkbench(props: WorkbenchProps) {
  const { state } = props;
  return (
    <DesktopNavigationProvider
      page={state.activePage}
      language={state.settings.language}
    >
      <WorkbenchLayout {...props} />
    </DesktopNavigationProvider>
  );
}

function SettingsEntry({
  active,
  label,
  navigate,
}: {
  active: boolean;
  label: string;
  navigate: NavigationGuard;
}) {
  const { action, onCommand } = useHost();
  const [section, setSection] = useNavigationState<string | null>(
    "settings",
    "section",
    null,
  );
  const open = useCallback(() => {
    if (active && section === null) return;
    navigate(() => {
      setSection(null);
      if (!active) void action({ type: "page.select", page: "settings" });
    });
  }, [active, action, navigate, section, setSection]);
  useEffect(
    () =>
      onCommand((command) => {
        if (command.type === "settings.open") open();
      }),
    [onCommand, open],
  );
  return (
    <button
      type="button"
      className="rail-button"
      aria-label={label}
      aria-current={active ? "page" : undefined}
      aria-controls="desktop-settings"
      onClick={open}
    >
      <SettingsIcon size={18} aria-hidden />
      <span className="rail-label" aria-hidden>
        {label}
      </span>
    </button>
  );
}

function WorkbenchLayout({
  state,
  version,
  platform,
  companionVisible = false,
  railAccessory,
  preview = false,
}: WorkbenchProps) {
  const { action } = useHost();
  const desktop = platform !== undefined;
  const t = translator(state.settings.language);
  const [clearDialogOpen, setClearDialogOpen] = useState(false);
  const canClearContext =
    (state.chatConnection === "connected" || !!state.unreadableSessionId) &&
    !!state.clientInfo?.jobs.includes("create_chat_session") &&
    !state.pending?.streaming;
  const [setupBlocking, setSetupBlocking] = useState(!preview);
  // File-backed pages own their drafts and requests for exactly one workspace.
  const scope = JSON.stringify([
    state.settings.endpoint,
    state.clientInfo?.workspace_dir,
  ]);
  useEffect(() => {
    setClearDialogOpen(false);
  }, [state.activePage, scope]);
  const [collapsed, setCollapsed] = useState<
    Partial<Record<StudioPage, boolean>>
  >(() => {
    try {
      return Object.fromEntries(
        WORKBENCH_PAGES.flatMap((page) => {
          const saved = localStorage.getItem(`sidebar:${page}:collapsed`);
          return saved === null ? [] : [[page, saved === "true"]];
        }),
      );
    } catch {
      return {};
    }
  });
  const [compact, setCompact] = useState(false);
  useEffect(() => {
    const viewport = window.matchMedia("(max-width: 640px)");
    const update = () => setCompact(viewport.matches);
    update();
    viewport.addEventListener("change", update);
    return () => viewport.removeEventListener("change", update);
  }, []);
  const sidebarCollapsed = (page: StudioPage) => collapsed[page] ?? compact;
  const setSidebarCollapsed = useCallback(
    (value: boolean, page = state.activePage) => {
      setCollapsed((current) => ({ ...current, [page]: value }));
      try {
        localStorage.setItem(`sidebar:${page}:collapsed`, String(value));
      } catch {
        /* In-memory state still works. */
      }
    },
    [state.activePage],
  );
  const activeSidebarCollapsed = sidebarCollapsed(state.activePage);
  const closeCompactSidebar = () => {
    if (compact && !activeSidebarCollapsed) setSidebarCollapsed(true);
  };
  useEffect(() => {
    if (!platform) return;
    const toggle = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented ||
        event.isComposing ||
        event.repeat ||
        event.altKey ||
        !event.shiftKey ||
        event.code !== "KeyS"
      )
        return;
      if (
        platform === "darwin"
          ? !event.metaKey || event.ctrlKey
          : !event.ctrlKey || event.metaKey
      )
        return;
      event.preventDefault();
      setSidebarCollapsed(!activeSidebarCollapsed);
    };
    window.addEventListener("keydown", toggle);
    return () => window.removeEventListener("keydown", toggle);
  }, [platform, activeSidebarCollapsed, setSidebarCollapsed, state.activePage]);
  const settingsOpen = state.activePage === "settings";
  const settingsSection = useRef<string | null>(null);
  const rememberSettingsSection = useCallback((section: string | null) => {
    settingsSection.current = section;
  }, []);
  useSpeechPlayback(state);
  const desktopNavigation = useDesktopNavigation();
  const navigate = useCallback(
    (next: () => void) => {
      const guardNavigation = desktopNavigation;
      if (guardNavigation) guardNavigation(next);
      else next();
    },
    [desktopNavigation],
  );
  const select = (page: StudioPage) => {
    if (page !== state.activePage)
      navigate(() => void action({ type: "page.select", page }));
  };
  const content = (
    <Tabs.Root
      inert={setupBlocking}
      orientation="vertical"
      value={state.activePage}
      onValueChange={(value) => select(value as StudioPage)}
      className="workspace-shell"
      data-transparent-background={state.settings.transparentBackground}
    >
      <div className="workspace-rail">
        <Tabs.List className="workspace-tabs" aria-label={t("navigation")}>
          <Tabs.Trigger
            className="rail-button remy-mark"
            value="remy"
            aria-label="Remy"
          >
            <span className="rail-label" aria-hidden>
              Remy
            </span>
            {state.unread > 0 && <i className="tab-dot" aria-hidden />}
          </Tabs.Trigger>
          <Tabs.Trigger
            className="rail-button"
            value="tasks"
            aria-label={t("proactiveIntelligence")}
          >
            <Sparkles size={18} aria-hidden />
            <span className="rail-label" aria-hidden>
              {t("proactiveIntelligence")}
            </span>
          </Tabs.Trigger>
          <Tabs.Trigger
            className="rail-button"
            value="notebook"
            aria-label={t("notebook")}
          >
            <Leaf size={18} aria-hidden />
            <span className="rail-label" aria-hidden>
              {t("notebook")}
            </span>
          </Tabs.Trigger>
          <Tabs.Trigger
            className="rail-button"
            value="knowledge"
            aria-label={t("memory")}
          >
            <BookOpen size={18} aria-hidden />
            <span className="rail-label" aria-hidden>
              {t("memory")}
            </span>
          </Tabs.Trigger>
        </Tabs.List>
        <div className="rail-actions">
          {railAccessory}
          <SettingsEntry
            active={settingsOpen}
            label={t("settings")}
            navigate={navigate}
          />
        </div>
      </div>
      <div className="workspace-content">
        {WORKBENCH_PAGES.map((page) => {
          if (preview && page !== "remy") return null;
          const Page =
            page === "settings" || page === "remy"
              ? null
              : {
                  tasks: Tasks,
                  notebook: Notebook,
                  knowledge: Knowledge,
                }[page];
          const pageProps = {
            state,
            collapsed: sidebarCollapsed(page),
            onNavigate: closeCompactSidebar,
          };
          return (
            <Tabs.Content
              key={page}
              value={page}
              data-workspace-page={page}
              id={page === "settings" ? "desktop-settings" : undefined}
              inert={state.activePage !== page}
              forceMount
              className="workspace-page"
            >
              {page === "remy" ? (
                <AgentWorkspace
                  {...pageProps}
                  canClearContext={canClearContext}
                  clearDialogOpen={clearDialogOpen}
                  onClearDialogChange={setClearDialogOpen}
                />
              ) : Page ? (
                <Page {...pageProps} />
              ) : (
                <Settings
                  state={state}
                  version={version}
                  companionVisible={companionVisible}
                  desktop={desktop}
                  windowTransparency={platform === "darwin"}
                  open={settingsOpen}
                  navigate={navigate}
                  onSectionChange={rememberSettingsSection}
                  collapsed={sidebarCollapsed(page)}
                  onNavigate={closeCompactSidebar}
                />
              )}
            </Tabs.Content>
          );
        })}
      </div>
    </Tabs.Root>
  );
  const layout = (
    <DesktopLayout.Provider
      value={{
        settings: state.settings,
        platform,
        setSidebarCollapsed,
      }}
    >
      {!preview && (
        <BackendSetup
          state={state}
          desktop={desktop}
          onBlockingChange={setSetupBlocking}
          connections={<SetupConnections state={state} />}
        />
      )}
      {(desktop || state.connection !== "locked") && content}
    </DesktopLayout.Provider>
  );
  const endpoint = state.settings.endpoint;
  return (
    <BackendProvider key={endpoint} endpoint={endpoint}>
      <NavigationProvider
        key={scope}
        documentTarget={state.documentTarget}
        page={state.activePage}
        initialSettingsSection={settingsSection.current}
        onSelect={(page) => action({ type: "page.select", page })}
        navigate={navigate}
      >
        <TimelineLayout.Provider value={PlatformTimeline}>
          {layout}
        </TimelineLayout.Provider>
      </NavigationProvider>
    </BackendProvider>
  );
}
