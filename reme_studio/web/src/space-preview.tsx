import { createRoot } from "react-dom/client";
import { initialStudioState } from "../../client/src/controller.ts";
import { defaultSettings } from "../../client/src/settings.ts";
import Workbench from "../../workbench/src/desktop/workbench.tsx";
import { HostContext, type WorkbenchHost } from "../../workbench/src/host.ts";
import "../../workbench/src/style.css";
import "../../workbench/src/materials.css";
import "../../workbench/src/workspace.css";
import "./space-preview.css";

// The preview has no controller, storage, or transport to a workspace.
const guide = document.querySelector<HTMLElement>(".reme-guide");
const language = guide?.lang === "zh-CN" ? "zh" : "en";
document.documentElement.lang = language === "zh" ? "zh-CN" : "en";
const state = initialStudioState({
  ...defaultSettings,
  language,
  theme: "light",
});
state.connection = "connected";
state.chatConnection = "connected";
const readOnly = async (): Promise<never> => {
  throw new Error("This workspace is a read-only preview.");
};
const host: WorkbenchHost = {
  action: async () => {},
  workspace: readOnly,
  transcribe: readOnly,
  onCommand: () => () => {},
};

document
  .querySelector(".reme-screen")
  ?.addEventListener("click", () => guide?.focus());
createRoot(document.getElementById("root")!).render(
  <HostContext.Provider value={host}>
    <Workbench state={state} version={__STUDIO_VERSION__} preview />
  </HostContext.Provider>,
);
