import { createContext, useContext, useState, type ReactNode } from "react";
import type { LaunchConfig } from "../../client/src/backend.ts";
import { useResource } from "./resources.ts";

const BackendAccess = createContext({
  endpoint: "",
  launch: undefined as LaunchConfig | undefined,
  setLaunch: (_launch: LaunchConfig | undefined) => {},
});

export function BackendProvider({
  endpoint,
  children,
}: {
  endpoint: string;
  children: ReactNode;
}) {
  const [launch, setLaunch] = useState<LaunchConfig>();
  return (
    <BackendAccess.Provider value={{ endpoint, launch, setLaunch }}>
      {children}
    </BackendAccess.Provider>
  );
}

export function useBackendRequest() {
  return { ...useContext(BackendAccess), request: useResource() };
}
