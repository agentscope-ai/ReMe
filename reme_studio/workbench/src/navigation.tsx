import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useRef,
  useState,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
} from "react";
import type { StudioPage } from "../../client/src/protocol.ts";
import type { NavigationGuard } from "../../client/src/backend.ts";
import {
  travel,
  visit,
  type DocumentTarget,
  type HistoryPolicy,
  type NavigationHistory,
  type NavigationLocation,
  type NavigationValues,
} from "./navigation-history.ts";

const desktopHistory: HistoryPolicy = {
  start: (location) => ({ entries: [location], index: 0 }),
  record: visit,
};

type Locations = Partial<Record<StudioPage, NavigationValues>>;
type PendingNavigation = {
  source: StudioPage;
  target: NavigationLocation;
  ready: boolean;
};

const NavigationContext = createContext<{
  locations: Locations;
  update: (
    page: StudioPage,
    key: string,
    initial: unknown,
    update: (value: unknown) => unknown,
  ) => void;
  block: (page: StudioPage, id: string, blocked: boolean) => void;
  canBack: boolean;
  canForward: boolean;
  blocked: boolean;
  back: () => void;
  forward: () => void;
  error: unknown;
  direction: -1 | 1;
  resetLocation: (page: StudioPage, values: NavigationValues) => void;
} | null>(null);

export function NavigationProvider({
  page,
  onSelect,
  navigate,
  children,
  policy = desktopHistory,
  documentTarget,
  initialSettingsSection = null,
}: {
  policy?: HistoryPolicy;
  documentTarget?: DocumentTarget | null;
  initialSettingsSection?: string | null;
  page: StudioPage;
  onSelect: (page: StudioPage) => Promise<void>;
  navigate?: NavigationGuard;
  children: ReactNode;
}) {
  const [locations, setLocations] = useState<Locations>(() =>
    initialSettingsSection
      ? { settings: { section: initialSettingsSection } }
      : {},
  );
  const [history, setHistory] = useState<NavigationHistory>(() => {
    const location = { page, values: locations[page] ?? {} };
    return policy.start(location);
  });
  const [pending, setPending] = useState<PendingNavigation | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [direction, setDirection] = useState<-1 | 1>(1);
  const [blocked, setBlocked] = useState<Record<string, StudioPage>>({});
  const current = useRef({ page, locations, history });
  current.current = { page, locations, history };
  const request = useRef<PendingNavigation | null>(null);
  const visitedDocument = useRef<number | undefined>(undefined);

  useEffect(() => {
    const location = { page, values: locations[page] ?? {} };
    if (pending) {
      if (
        pending.ready &&
        (page === pending.target.page || page !== pending.source)
      ) {
        request.current = null;
        setPending(null);
      }
      return;
    }
    // Coalesce a page change and the child effects that open its requested item.
    const timer = setTimeout(() => {
      let linked = false;
      if (!documentTarget) visitedDocument.current = undefined;
      else if (
        policy.linkedDocument &&
        page === "knowledge" &&
        documentTarget.request !== visitedDocument.current
      ) {
        if (!policy.linkedDocument(location, documentTarget)) return;
        visitedDocument.current = documentTarget.request;
        linked = true;
      }
      setHistory((previous) => policy.record(previous, location, linked));
    }, 0);
    return () => clearTimeout(timer);
  }, [page, locations, pending, policy, documentTarget]);

  const update = useCallback(
    (
      page: StudioPage,
      key: string,
      initial: unknown,
      apply: (value: unknown) => unknown,
    ) => {
      setDirection(1);
      setLocations((previous) => {
        const values = previous[page] ?? {};
        const before = key in values ? values[key] : initial;
        const value = apply(before);
        if (JSON.stringify(before) === JSON.stringify(value)) return previous;
        const next = { ...values };
        if (JSON.stringify(value) === JSON.stringify(initial)) delete next[key];
        else next[key] = value;
        return { ...previous, [page]: next };
      });
    },
    [],
  );
  const block = useCallback(
    (page: StudioPage, id: string, blocked: boolean) => {
      setBlocked((previous) => {
        const next = { ...previous };
        if (blocked) next[id] = page;
        else delete next[id];
        return next;
      });
    },
    [],
  );
  const move = (delta: -1 | 1) => {
    if (request.current || (navigate && Object.values(blocked).includes(page)))
      return;
    const apply = () => {
      if (request.current) return;
      const previous = current.current;
      const origin =
        policy.syncBeforeTravel?.(previous.history, {
          page: previous.page,
          values: previous.locations[previous.page] ?? {},
        }) ?? previous.history;
      const next = travel(origin, delta);
      if (next === origin) return;
      const target = next.entries[next.index];
      setDirection(delta);
      const operation = { source: previous.page, target, ready: false };
      request.current = operation;
      setPending(operation);
      setError(null);
      setLocations((values) => ({ ...values, [target.page]: target.values }));
      setHistory(policy.discardForward?.(next) ?? next);
      void (async () => {
        try {
          if (target.page !== previous.page) await onSelect(target.page);
          if (request.current === operation)
            setPending({ ...operation, ready: true });
        } catch (reason) {
          if (request.current !== operation) return;
          request.current = null;
          setPending(null);
          setLocations(previous.locations);
          setHistory(previous.history);
          setError(reason);
        }
      })();
    };
    if (navigate) navigate(apply);
    else apply();
  };
  const enabled = !pending && !Object.values(blocked).includes(page);
  return (
    <NavigationContext.Provider
      value={{
        locations,
        update,
        block,
        canBack: enabled && history.index > 0,
        canForward: enabled && history.index < history.entries.length - 1,
        blocked: !enabled,
        back: () => move(-1),
        forward: () => move(1),
        error,
        direction,
        resetLocation: (target, values) => {
          setDirection(1);
          setLocations((previous) => ({
            ...previous,
            [target]: values,
          }));
        },
      }}
    >
      {children}
    </NavigationContext.Provider>
  );
}

export function useNavigation() {
  return useContext(NavigationContext);
}

/** Keep destinations in the renderer's workspace history; drafts remain component-owned. */
export function useNavigationState<T>(
  page: StudioPage,
  key: string,
  initial: T,
): [T, Dispatch<SetStateAction<T>>] {
  const navigation = useNavigation();
  const [fallback, setFallback] = useState(initial);
  const initialValue = useRef(fallback).current;
  const values = navigation?.locations[page];
  const value = values && key in values ? (values[key] as T) : initialValue;
  const update = navigation?.update;
  const setValue: Dispatch<SetStateAction<T>> = useCallback(
    (next) => {
      if (!update) return setFallback(next);
      update(page, key, initialValue, (current) =>
        typeof next === "function"
          ? (next as (value: T) => T)(current as T)
          : next,
      );
    },
    [update, page, key, initialValue],
  );
  return navigation ? [value, setValue] : [fallback, setValue];
}

export function useNavigationBlocker(page: StudioPage, blocked: boolean) {
  const block = useNavigation()?.block;
  const id = useId();
  useEffect(() => {
    if (!block || !blocked) return;
    block(page, id, true);
    return () => block(page, id, false);
  }, [block, page, id, blocked]);
}
