/// <reference types="vite/client" />

import { useEffect, useLayoutEffect, useSyncExternalStore } from "react";
import { createRoot } from "react-dom/client";
import { BrowserHost } from "../../client/src/browser-host.ts";
import { normalizeEndpoint } from "../../client/src/settings.ts";
import {
  HostContext,
  workbenchHost,
  type WorkbenchHost,
} from "../../workbench/src/host.ts";
import {
  mobileFetch,
  nativeLocation,
  nativeRequest,
  nativeSettings,
  openNativeRecorder,
  platform,
  requestLocalNetwork,
} from "./native-bridge.ts";
import { installPressFeedback } from "./press-feedback.ts";
import MobileWorkbench from "../../workbench/src/mobile/workbench.tsx";
import "../../workbench/src/style.css";
import "../../workbench/src/materials.css";
import "../../workbench/src/workspace.css";
import "../../workbench/src/mobile.css";

declare const __STUDIO_VERSION__: string;

document.documentElement.dataset.platform = platform;

const browser = new BrowserHost({
  discoverDefault: false,
  remoteOnly: true,
  systemNotifications: false,
  fetchRequest: mobileFetch,
  locationSource: nativeLocation,
  settingsBackend: nativeSettings,
  async openExternal(url) {
    if (!(await nativeRequest({ action: "openExternal", value: url })).success)
      throw new Error(
        document.documentElement.lang === "zh-CN"
          ? "无法在浏览器中打开链接。"
          : "Could not open the link in the browser.",
      );
  },
});

const workbench = workbenchHost(browser);
const host: WorkbenchHost = {
  ...workbench,
  mobileBackState: (state, revision) => {
    if (platform === "ios")
      void nativeRequest({ action: "back.state", state, revision });
  },
  openRecorder: openNativeRecorder,
  async action(action) {
    if (
      action.type === "connection.connect" ||
      action.type === "connection.add" ||
      (action.type === "connection.edit" &&
        (action.token !== undefined || action.platformToken !== undefined))
    )
      await requestLocalNetwork?.(normalizeEndpoint(action.endpoint));
    await workbench.action(action);
  },
};
function App() {
  const state = useSyncExternalStore(browser.subscribe, browser.snapshot);
  const { theme, language } = state.settings;
  useEffect(installPressFeedback, []);
  useEffect(() => browser.start(), []);
  useLayoutEffect(() => {
    document.documentElement.lang = language === "zh" ? "zh-CN" : "en";
    document.documentElement.dataset.theme = theme;
    const scheme = matchMedia("(prefers-color-scheme: dark)");
    const update = () =>
      void nativeRequest({
        action: "theme",
        value: theme === "system" ? (scheme.matches ? "dark" : "light") : theme,
      });
    update();
    scheme.addEventListener("change", update);
    return () => scheme.removeEventListener("change", update);
  }, [language, theme]);
  return (
    <HostContext.Provider value={host}>
      <MobileWorkbench state={state} version={__STUDIO_VERSION__} />
    </HostContext.Provider>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
