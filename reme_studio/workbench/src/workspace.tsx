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
import { translator } from "../../client/src/i18n.ts";
import type { StudioState, StudioPage } from "../../client/src/protocol.ts";
import { WORKBENCH_PAGES } from "../../client/src/protocol.ts";
import { useHost } from "./host.ts";
import { useSpeechPlayback } from "./speech/playback.ts";
import { MobileNavigation } from "./mobile/navigation.tsx";
import { MobileBackScope } from "./mobile/back-layers.tsx";
import { MobileBackProvider } from "./mobile/back.tsx";
import AgentWorkspace from "./agent-workspace.tsx";
import Tasks from "./tasks/index.tsx";
import Settings from "./settings.tsx";
import BackendSetup from "./backend-setup.tsx";
import { BackendProvider } from "./backend-access.tsx";
import type { NavigationGuard } from "../../client/src/backend.ts";
import Knowledge from "./knowledge/index.tsx";
import Notebook from "./notebook/index.tsx";
import { WorkspaceLayout } from "./workspace-titlebar.tsx";
import { NavigationProvider } from "./navigation.tsx";

export default function Workbench({
  state,
  version,
  platform,
  companionVisible = false,
  railAccessory,
  mobile = false,
  preview = false,
}: {
  state: StudioState;
  version: string;
  platform?: string;
  companionVisible?: boolean;
  railAccessory?: ReactNode;
  mobile?: boolean;
  preview?: boolean;
}) {
  const { action, onCommand } = useHost();
  const desktop = !mobile && platform !== undefined;
  const t = translator(state.settings.language);
  const pages = useRef<HTMLDivElement>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [clearDialogOpen, setClearDialogOpen] = useState(false);
  const canClearContext =
    (state.chatConnection === "connected" || !!state.unreadableSessionId) &&
    !!state.clientInfo?.jobs.includes("create_chat_session") &&
    !state.pending?.streaming;
  const [setupBlocking, setSetupBlocking] = useState(!desktop && !preview);
  // File-backed pages own their drafts and requests for exactly one workspace.
  const scope = JSON.stringify([
    state.settings.endpoint,
    state.clientInfo?.workspace_dir,
  ]);
  useEffect(() => {
    setMenuOpen(false);
    setClearDialogOpen(false);
  }, [state.activePage, scope]);
  const [collapsed, setCollapsed] = useState<
    Partial<Record<StudioPage, boolean>>
  >(() => {
    if (mobile) return {};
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
    if (mobile) return;
    const viewport = window.matchMedia("(max-width: 640px)");
    const update = () => setCompact(viewport.matches);
    update();
    viewport.addEventListener("change", update);
    return () => viewport.removeEventListener("change", update);
  }, [mobile]);
  const sidebarCollapsed = (page: StudioPage) =>
    mobile && state.activePage !== page
      ? true
      : (collapsed[page] ?? (mobile || compact));
  const setSidebarCollapsed = useCallback(
    (value: boolean, page = state.activePage) => {
      setCollapsed((current) => ({ ...current, [page]: value }));
      if (mobile) return;
      try {
        localStorage.setItem(`sidebar:${page}:collapsed`, String(value));
      } catch {
        /* In-memory state still works. */
      }
    },
    [mobile, state.activePage],
  );
  const activeSidebarCollapsed = sidebarCollapsed(state.activePage);
  const closeCompactSidebar = () => {
    if (mobile || (compact && !activeSidebarCollapsed))
      setSidebarCollapsed(true);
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
  useEffect(() => {
    if (!mobile && state.documentTarget && !compact)
      setCollapsed((value) => ({ ...value, knowledge: false }));
  }, [state.documentTarget, compact, mobile]);
  const lastPage = useRef<Exclude<StudioPage, "settings">>("remy");
  const settingsOpen = state.activePage === "settings";
  useEffect(() => {
    if (state.activePage !== "settings") lastPage.current = state.activePage;
  }, [state.activePage]);
  useSpeechPlayback(state);
  const guard = useRef<NavigationGuard | null>(null);
  const registerGuard = useCallback((value: NavigationGuard | null) => {
    guard.current = value;
  }, []);
  const navigate = useCallback((next: () => void) => {
    if (guard.current) guard.current(next);
    else next();
  }, []);
  const select = (page: StudioPage) => {
    if (page !== state.activePage)
      navigate(() => void action({ type: "page.select", page }));
  };
  useEffect(
    () =>
      onCommand((command) => {
        if (command.type === "settings.open") select("settings");
      }),
    [],
  );
  const content = (
    <Tabs.Root
      inert={setupBlocking}
      orientation={mobile ? "horizontal" : "vertical"}
      value={state.activePage}
      onValueChange={(value) => select(value as StudioPage)}
      className="workspace-shell"
      data-transparent-background={state.settings.transparentBackground}
    >
      {!mobile && (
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
            <button
              type="button"
              className="rail-button"
              aria-label={t("settings")}
              aria-pressed={settingsOpen}
              aria-controls="desktop-settings"
              onClick={() =>
                select(settingsOpen ? lastPage.current : "settings")
              }
            >
              <SettingsIcon size={18} aria-hidden />
              <span className="rail-label" aria-hidden>
                {t("settings")}
              </span>
            </button>
          </div>
        </div>
      )}
      <div className="workspace-content" ref={pages}>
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
          const label = {
            remy: "Remy",
            tasks: t("proactiveIntelligence"),
            notebook: t("notebook"),
            knowledge: t("memory"),
            settings: t("settings"),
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
              {...(mobile
                ? {
                    role: "region",
                    "aria-labelledby": undefined,
                    "aria-label": label,
                  }
                : {})}
              id={page === "settings" ? "desktop-settings" : undefined}
              inert={state.activePage !== page}
              forceMount
              className="workspace-page"
            >
              <MobileBackScope
                active={mobile && state.activePage === page && !setupBlocking}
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
                    registerGuard={registerGuard}
                    collapsed={sidebarCollapsed(page)}
                    onNavigate={closeCompactSidebar}
                  />
                )}
              </MobileBackScope>
            </Tabs.Content>
          );
        })}
      </div>
      {mobile && (
        <MobileNavigation
          state={state}
          pages={pages}
          navigate={navigate}
          canClearContext={canClearContext}
          onClearContext={() => setClearDialogOpen(true)}
        />
      )}
    </Tabs.Root>
  );
  const layout = (
    <WorkspaceLayout.Provider
      value={{
        settings: state.settings,
        platform,
        setSidebarCollapsed,
        mobile,
        mobileNavigation: { open: menuOpen, setOpen: setMenuOpen },
      }}
    >
      {!desktop && !preview && (
        <BackendSetup state={state} onBlockingChange={setSetupBlocking} />
      )}
      {(desktop || state.connection !== "locked") &&
        (mobile ? <div className="mobile-workbench">{content}</div> : content)}
    </WorkspaceLayout.Provider>
  );
  const endpoint = state.settings.endpoint;
  return (
    <BackendProvider key={endpoint} endpoint={endpoint}>
      <NavigationProvider
        key={scope}
        mobile={mobile}
        documentTarget={state.documentTarget}
        page={state.activePage}
        onSelect={(page) => action({ type: "page.select", page })}
        navigate={navigate}
      >
        {mobile ? (
          <MobileBackProvider
            page={state.activePage}
            setup={setupBlocking}
            language={state.settings.language}
          >
            {layout}
          </MobileBackProvider>
        ) : (
          layout
        )}
      </NavigationProvider>
    </BackendProvider>
  );
}
