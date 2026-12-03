import { useContext, useEffect, useState, type RefObject } from "react";
import {
  Bell,
  BookOpen,
  Eraser,
  Inbox,
  Leaf,
  Settings,
  Sparkles,
} from "lucide-react";
import { errorText, translator } from "../../../client/src/i18n.ts";
import type { StudioPage, StudioState } from "../../../client/src/protocol.ts";
import type { NavigationGuard } from "../../../client/src/backend.ts";
import { useHost } from "../host.ts";
import { useNavigation, useNavigationState } from "../navigation.tsx";
import { WorkspaceLayout } from "../workspace-titlebar.tsx";
import { taskDirectory, type TaskLocation } from "../tasks/sidebar.tsx";
import MobileDrawer from "./drawer.tsx";
import { useMobilePageMotion } from "./motion.ts";

export function MobileNavigation({
  state,
  pages,
  navigate,
  canClearContext,
  onClearContext,
}: {
  state: StudioState;
  pages: RefObject<HTMLElement | null>;
  navigate: NavigationGuard;
  canClearContext: boolean;
  onClearContext: () => void;
}) {
  const { action } = useHost();
  const menu = useContext(WorkspaceLayout)!.mobileNavigation!;
  const navigation = useNavigation();
  const [, setTaskLocation] = useNavigationState<TaskLocation>(
    "tasks",
    "location",
    taskDirectory,
  );
  const [, setSection] = useNavigationState("remy", "section", "chat");
  const [error, setError] = useState<unknown>(null);
  const t = translator(state.settings.language);
  useMobilePageMotion(
    pages,
    state.activePage,
    true,
    navigation?.direction ?? 1,
  );
  const select = (page: StudioPage, section?: string) => {
    if (navigation?.blocked) return;
    navigate(() => {
      setError(null);
      setSection(section ?? "chat");
      if (page === "tasks") setTaskLocation(taskDirectory);
      const move = async () => {
        if (state.activePage !== page)
          await action({ type: "page.select", page });
        menu.setOpen(false);
      };
      void move().catch(setError);
    });
  };
  return (
    <MobileDrawer
      id="mobile-navigation"
      title="ReMe"
      language={state.settings.language}
      open={menu.open}
      onClose={() => menu.setOpen(false)}
    >
      <nav className="mobile-global-navigation" aria-label={t("navigation")}>
        <div className="mobile-global-shortcuts">
          {(
            [
              ["tasks", "proactiveIntelligence", Sparkles],
              ["notebook", "notebook", Leaf],
              ["knowledge", "memory", BookOpen],
            ] as const
          ).map(([page, label, Icon]) => (
            <button
              key={page}
              type="button"
              data-page={page}
              disabled={navigation?.blocked}
              onClick={() => select(page)}
            >
              <Icon size={23} aria-hidden />
              <span>{t(label)}</span>
            </button>
          ))}
        </div>
        <button
          type="button"
          className="mobile-global-row"
          disabled={navigation?.blocked}
          onClick={() => select("remy", "reminders")}
        >
          <Bell size={21} aria-hidden />
          {t("reminders")}
          {state.unread > 0 && (
            <span className="mobile-global-count">{state.unread}</span>
          )}
        </button>
        <button
          type="button"
          className="mobile-global-row"
          disabled={navigation?.blocked}
          onClick={() => select("remy", "inbox")}
        >
          <Inbox size={21} aria-hidden />
          {t("inbox")}
        </button>
        <button
          type="button"
          className="mobile-global-row"
          disabled={!canClearContext || navigation?.blocked}
          onClick={() => {
            menu.setOpen(false);
            onClearContext();
          }}
        >
          <Eraser size={21} aria-hidden />
          {t("clearContext")}
        </button>
        <button
          type="button"
          className="mobile-global-row mobile-global-settings"
          data-page="settings"
          disabled={navigation?.blocked}
          onClick={() => select("settings")}
        >
          <Settings size={21} aria-hidden />
          {t("settings")}
        </button>
      </nav>
      {error != null && (
        <p className="action-error" role="alert">
          {errorText(error, state.settings.language)}
        </p>
      )}
    </MobileDrawer>
  );
}

/** Dialogs, editors and recording consume Back before workspace history. */
export function MobileBackNavigation() {
  const navigation = useNavigation();
  useEffect(() => {
    const back = (event: Event) => {
      if (event.defaultPrevented) return;
      if (navigation?.blocked) {
        event.preventDefault();
        return;
      }
      const parent = document.querySelector<HTMLButtonElement>(
        '.workspace-page[data-state="active"] [data-mobile-back]',
      );
      if (parent) {
        event.preventDefault();
        if (!parent.disabled) parent.click();
        return;
      }
      if (!navigation?.canBack) return;
      event.preventDefault();
      navigation.back();
    };
    window.addEventListener("reme-mobile-back", back);
    return () => window.removeEventListener("reme-mobile-back", back);
  }, [navigation]);
  return null;
}
