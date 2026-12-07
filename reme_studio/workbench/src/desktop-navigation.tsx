import {
  createContext,
  useCallback,
  useContext,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { translator, type Language } from "../../client/src/i18n.ts";
import type { NavigationGuard } from "../../client/src/backend.ts";
import type { StudioPage } from "../../client/src/protocol.ts";
import { SettingsDialog } from "./ui.tsx";

type Editor = { dirty: boolean; saving: boolean; leave?: () => void };
type ReadEditor = () => Editor;

const DesktopNavigation = createContext<{
  navigate: NavigationGuard;
  register: (page: StudioPage, editor: ReadEditor) => () => void;
} | null>(null);

export function DesktopNavigationProvider({
  page,
  language,
  children,
}: {
  page: StudioPage;
  language: Language;
  children: ReactNode;
}) {
  const editors = useRef<Partial<Record<StudioPage, ReadEditor>>>({});
  const [discard, setDiscard] = useState<{ run: () => void } | null>(null);
  const register = useCallback((page: StudioPage, editor: ReadEditor) => {
    editors.current[page] = editor;
    return () => {
      if (editors.current[page] === editor) delete editors.current[page];
    };
  }, []);
  const navigate = useCallback<NavigationGuard>(
    (next) => {
      if (discard) return;
      const read = editors.current[page];
      if (!read) return next();
      const editor = read();
      if (editor.saving) return;
      const leave = () => {
        editor.leave?.();
        next();
      };
      if (editor.dirty) {
        setDiscard({
          run: () => {
            if (editors.current[page] === read && !read().saving) leave();
          },
        });
      } else leave();
    },
    [discard, page],
  );
  const t = translator(language);
  return (
    <DesktopNavigation.Provider value={{ navigate, register }}>
      {children}
      {discard && (
        <SettingsDialog
          title={t("unsavedChanges")}
          close={() => setDiscard(null)}
        >
          <footer>
            <button
              className="secondary"
              autoFocus
              onClick={() => setDiscard(null)}
            >
              {t("keepEditing")}
            </button>
            <button
              className="primary destructive"
              onClick={() => {
                setDiscard(null);
                discard.run();
              }}
            >
              {t("discardChanges")}
            </button>
          </footer>
        </SettingsDialog>
      )}
    </DesktopNavigation.Provider>
  );
}

export function useDesktopNavigation() {
  return useContext(DesktopNavigation)?.navigate;
}

export function useDesktopEditor(
  page: StudioPage,
  active: boolean,
  editor: Editor,
) {
  const register = useContext(DesktopNavigation)?.register;
  const latest = useRef(editor);
  latest.current = editor;
  useLayoutEffect(() => {
    if (active) return register?.(page, () => latest.current);
  }, [active, page, register]);
}
