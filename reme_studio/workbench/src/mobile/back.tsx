import { useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { translator, type Language } from "../../../client/src/i18n.ts";
import type { StudioPage } from "../../../client/src/protocol.ts";
import { useNavigation } from "../navigation.tsx";
import { useHost } from "../host.ts";
import { SettingsDialog } from "../ui.tsx";
import {
  BackContext,
  MobileBack,
  dismissMobileKeyboard,
  useBackLayer,
} from "./back-layers.tsx";
import { mobileHome } from "./history.ts";

export type BackState =
  "page" | "layer" | "chatRoot" | "setupRoot" | "unavailable";
type BackResult = "handled" | "exit" | "unavailable";
const exitWindowMs = 2000;

declare global {
  interface Window {
    remeBack?: {
      commit: (source: "android" | "ios", revision?: number) => BackResult;
      reset: () => void;
    };
  }
}

function DiscardChanges({
  language,
  close,
  discard,
}: {
  language: Language;
  close: () => void;
  discard: () => void;
}) {
  const t = translator(language);
  useBackLayer(true, "confirmation", close);
  return (
    <SettingsDialog title={t("unsavedChanges")} close={close}>
      <footer>
        <button className="secondary" onClick={close}>
          {t("keepEditing")}
        </button>
        <button className="primary destructive" onClick={discard}>
          {t("discardChanges")}
        </button>
      </footer>
    </SettingsDialog>
  );
}

export function MobileBackProvider({
  page,
  setup,
  language,
  children,
}: {
  page: StudioPage;
  setup: boolean;
  language: Language;
  children: ReactNode;
}) {
  const navigation = useNavigation()!;
  const host = useHost();
  const [back] = useState(() => new MobileBack());
  const [hint, setHint] = useState(false);
  const [discard, setDiscard] = useState<{ run: () => void } | null>(null);
  const deadline = useRef(0);
  const timer = useRef<number | undefined>(undefined);
  const values = navigation.locations[page];
  const route = setup
    ? "setupRoot"
    : navigation.blocked
      ? "unavailable"
      : mobileHome({ page, values: values ?? {} })
        ? "chatRoot"
        : "page";
  const reset = () => {
    deadline.current = 0;
    window.clearTimeout(timer.current);
    setHint(false);
  };
  useLayoutEffect(() => {
    back.leave = navigation.back;
    back.confirm = (run) => setDiscard({ run });
    if (
      back.route !== route ||
      back.location !== values ||
      back.page !== page
    ) {
      back.route = route;
      back.location = values;
      back.page = page;
      back.invalidate();
    }
  });
  useLayoutEffect(() => {
    let live = true;
    let scheduled = false;
    const publish = () => {
      reset();
      // Children can register and unregister within the same React commit.
      if (scheduled) return;
      scheduled = true;
      queueMicrotask(() => {
        scheduled = false;
        if (live) host.mobileBackState?.(back.state, back.revision);
      });
    };
    back.changed = publish;
    publish();
    const commit = (
      source: "android" | "ios",
      revision?: number,
    ): BackResult => {
      if (revision !== undefined && revision !== back.revision)
        return "unavailable";
      const state = back.state;
      if (state === "page" || state === "layer") {
        reset();
        back.back();
        return "handled";
      }
      if (dismissMobileKeyboard()) {
        reset();
        return "handled";
      }
      if (state === "unavailable") return state;
      if (source === "ios") return "handled";
      const now = performance.now();
      if (now < deadline.current) {
        reset();
        return "exit";
      }
      deadline.current = now + exitWindowMs;
      setHint(true);
      timer.current = window.setTimeout(reset, exitWindowMs);
      return "handled";
    };
    window.remeBack = { commit, reset };
    for (const event of ["click", "input", "focusin", "visibilitychange"])
      document.addEventListener(event, reset, true);
    window.addEventListener("pagehide", reset);
    return () => {
      live = false;
      window.clearTimeout(timer.current);
      delete window.remeBack;
      back.changed = () => {};
      host.mobileBackState?.("unavailable", back.revision);
      for (const event of ["click", "input", "focusin", "visibilitychange"])
        document.removeEventListener(event, reset, true);
      window.removeEventListener("pagehide", reset);
    };
  }, [back, host]);
  return (
    <BackContext.Provider value={back}>
      {children}
      {discard && (
        <DiscardChanges
          language={language}
          close={() => setDiscard(null)}
          discard={() => {
            setDiscard(null);
            discard.run();
          }}
        />
      )}
      {hint && (
        <div className="mobile-exit-hint" role="status">
          {translator(language)("pressBackToExit")}
        </div>
      )}
    </BackContext.Provider>
  );
}
