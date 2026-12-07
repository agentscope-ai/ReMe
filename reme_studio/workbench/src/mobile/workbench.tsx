import { TimelineLayout } from "../timeline.tsx";
import PlatformTimeline from "./timeline.tsx";
import { useCallback, useEffect, useRef, useState } from "react";
import { translator } from "../../../client/src/i18n.ts";
import {
  WORKBENCH_PAGES,
  type StudioState,
} from "../../../client/src/protocol.ts";
import type { NavigationGuard } from "../../../client/src/backend.ts";
import { useHost } from "../host.ts";
import { useSpeechPlayback } from "../speech/playback.ts";
import { MobileNavigation } from "./navigation.tsx";
import { MobileBackScope } from "./back-layers.tsx";
import { MobileBackProvider } from "./back.tsx";
import AgentWorkspace from "./remy.tsx";
import Tasks from "./tasks.tsx";
import Settings from "./settings.tsx";
import BackendSetup from "../backend-setup.tsx";
import { SetupConnections } from "./connection-list.tsx";
import { BackendProvider } from "../backend-access.tsx";
import Knowledge from "./knowledge.tsx";
import Notebook from "./notebook.tsx";
import { MobileLayout } from "./context.ts";
import { mobileStack } from "./history.ts";
import { NavigationProvider } from "../navigation.tsx";

export default function MobileWorkbench({
  state,
  version,
}: {
  state: StudioState;
  version: string;
}) {
  const { action } = useHost();
  const t = translator(state.settings.language);
  const pages = useRef<HTMLDivElement>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [clearDialogOpen, setClearDialogOpen] = useState(false);
  const [setupBlocking, setSetupBlocking] = useState(true);
  const canClearContext =
    (state.chatConnection === "connected" || !!state.unreadableSessionId) &&
    !!state.clientInfo?.jobs.includes("create_chat_session") &&
    !state.pending?.streaming;
  const endpoint = state.settings.endpoint;
  const scope = JSON.stringify([endpoint, state.clientInfo?.workspace_dir]);
  useEffect(() => {
    setMenuOpen(false);
    setClearDialogOpen(false);
  }, [state.activePage, scope]);
  useSpeechPlayback(state);
  const guard = useRef<NavigationGuard | null>(null);
  const registerGuard = useCallback((value: NavigationGuard | null) => {
    guard.current = value;
  }, []);
  const navigate = useCallback((next: () => void) => {
    if (guard.current) guard.current(next);
    else next();
  }, []);
  const settingsOpen = state.activePage === "settings";
  const labels = {
    remy: "Remy",
    tasks: t("proactiveIntelligence"),
    notebook: t("notebook"),
    knowledge: t("memory"),
    settings: t("settings"),
  };
  const content = {
    remy: (
      <AgentWorkspace
        state={state}
        canClearContext={canClearContext}
        clearDialogOpen={clearDialogOpen}
        onClearDialogChange={setClearDialogOpen}
      />
    ),
    tasks: <Tasks state={state} />,
    notebook: <Notebook state={state} />,
    knowledge: <Knowledge state={state} />,
    settings: (
      <Settings
        state={state}
        version={version}
        open={settingsOpen}
        registerGuard={registerGuard}
      />
    ),
  };

  return (
    <BackendProvider key={endpoint} endpoint={endpoint}>
      <NavigationProvider
        key={scope}
        policy={mobileStack}
        documentTarget={state.documentTarget}
        page={state.activePage}
        onSelect={(page) => action({ type: "page.select", page })}
      >
        <MobileBackProvider
          page={state.activePage}
          setup={setupBlocking}
          language={state.settings.language}
        >
          <TimelineLayout.Provider value={PlatformTimeline}>
            <MobileLayout.Provider
              value={{
                language: state.settings.language,
                open: menuOpen,
                setOpen: setMenuOpen,
              }}
            >
              <BackendSetup
                state={state}
                onBlockingChange={setSetupBlocking}
                connections={<SetupConnections state={state} />}
              />
              {state.connection !== "locked" && (
                <div className="mobile-workbench">
                  <div className="mobile-shell" inert={setupBlocking}>
                    <div className="mobile-screens" ref={pages}>
                      {WORKBENCH_PAGES.map((page) => {
                        const active = state.activePage === page;
                        return (
                          <section
                            key={page}
                            role="region"
                            aria-label={labels[page]}
                            data-workspace-page={page}
                            data-state={active ? "active" : "inactive"}
                            inert={!active}
                            className="mobile-screen"
                          >
                            <MobileBackScope active={active && !setupBlocking}>
                              {content[page]}
                            </MobileBackScope>
                          </section>
                        );
                      })}
                    </div>
                    <MobileNavigation
                      state={state}
                      pages={pages}
                      navigate={navigate}
                      canClearContext={canClearContext}
                      onClearContext={() => setClearDialogOpen(true)}
                    />
                  </div>
                </div>
              )}
            </MobileLayout.Provider>
          </TimelineLayout.Provider>
        </MobileBackProvider>
      </NavigationProvider>
    </BackendProvider>
  );
}
