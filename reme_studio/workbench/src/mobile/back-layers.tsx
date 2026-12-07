import {
  createContext,
  useContext,
  useLayoutEffect,
  useRef,
  type ReactNode,
} from "react";
import type { BackState } from "./back.tsx";

export function dismissMobileKeyboard() {
  if (document.documentElement.dataset.keyboard !== "true") return false;
  if (document.activeElement instanceof HTMLElement)
    document.activeElement.blur();
  return true;
}

type Layer = { priority: number; close: () => void };
const priority = {
  editor: 1,
  input: 2,
  overlay: 3,
  form: 4,
  menu: 5,
  confirmation: 6,
} as const;
export class MobileBack {
  private layers = new Set<Layer>();
  route: BackState = "unavailable";
  location: unknown;
  page?: string;
  revision = 0;
  changed = () => {};
  leave = () => {};
  confirm = (_leave: () => void) => {};

  get top() {
    let top: Layer | undefined;
    for (const layer of this.layers)
      if (!top || layer.priority >= top.priority) top = layer;
    return top;
  }
  get state(): BackState {
    return this.top ? "layer" : this.route;
  }
  invalidate() {
    this.revision++;
    this.changed();
  }
  add(layer: Layer) {
    this.layers.add(layer);
    this.invalidate();
    return () => {
      this.layers.delete(layer);
      this.invalidate();
    };
  }
  back() {
    if (dismissMobileKeyboard()) return;
    const top = this.top;
    if (top) top.close();
    else if (this.route === "page") this.leave();
  }
}

export const BackContext = createContext<MobileBack | null>(null);
export const useMobileBack = () => useContext(BackContext);

export function MobileBackScope({
  active,
  children,
}: {
  active: boolean;
  children: ReactNode;
}) {
  const back = useMobileBack();
  return (
    <BackContext.Provider value={active ? back : null}>
      {children}
    </BackContext.Provider>
  );
}

export function useBackLayer(
  enabled: boolean,
  level: keyof typeof priority,
  close: () => void,
) {
  const back = useMobileBack();
  const latest = useRef(close);
  useLayoutEffect(() => {
    latest.current = close;
  });
  useLayoutEffect(() => {
    if (enabled && back)
      return back.add({
        priority: priority[level],
        close: () => latest.current(),
      });
  }, [back, enabled, level]);
}

/** A nested editor closes to its owner. A full-page form returns to the preceding destination. */
export function useEditorBack(
  enabled: boolean,
  dirty: boolean,
  busy: boolean,
  close?: () => void,
  inDialog = false,
) {
  const back = useMobileBack();
  useBackLayer(enabled, inDialog ? "form" : "editor", () => {
    if (!back || busy) return;
    const leave = close ?? back.leave;
    if (dirty) back.confirm(leave);
    else leave();
  });
}
