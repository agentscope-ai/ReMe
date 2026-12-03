import { createContext, useContext } from "react";
import type { LaunchConfig } from "../../client/src/backend.ts";
import { useResource } from "./resources.ts";

export const BackendAccess = createContext({
  endpoint: "",
  launch: undefined as LaunchConfig | undefined,
  setLaunch: (_launch: LaunchConfig | undefined) => {},
});

export function useBackendRequest() {
  return { ...useContext(BackendAccess), request: useResource() };
}
