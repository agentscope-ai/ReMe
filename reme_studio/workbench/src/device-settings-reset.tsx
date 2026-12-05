import { useState } from "react";
import { RotateCcw } from "lucide-react";
import { errorText, translator } from "../../client/src/i18n.ts";
import type { StudioAction, StudioState } from "../../client/src/protocol.ts";
import { useHost } from "./host.ts";
import { SettingsDialog } from "./ui.tsx";

export default function DeviceSettingsReset({
  state,
  onReset,
  desktop = false,
}: {
  state: StudioState;
  onReset?: () => void;
  desktop?: boolean;
}) {
  const { action } = useHost();
  const t = translator(state.settings.language);
  const [revision, setRevision] = useState<number>();
  const [busy, setBusy] = useState(false);
  const [issue, setIssue] = useState("");
  const resetDisabled = busy || Boolean(state.pending?.streaming);
  async function run(
    request: Extract<
      StudioAction,
      { type: "settings.reload" | "settings.reset" }
    >,
  ) {
    setBusy(true);
    setIssue("");
    try {
      await action(request);
      if (request.type === "settings.reset") onReset?.();
    } catch (error) {
      setIssue(errorText(error, state.settings.language));
    } finally {
      setBusy(false);
      setRevision(undefined);
    }
  }
  return (
    <div className="device-settings-reset">
      <button
        className="device-reset-trigger"
        type="button"
        disabled={resetDisabled}
        onClick={() => setRevision(state.settingsRevision)}
      >
        <RotateCcw size={17} aria-hidden />
        {t("resetDeviceSettings")}
      </button>
      {(state.settingsError || issue) && (
        <button
          type="button"
          className="secondary"
          disabled={busy}
          onClick={() => void run({ type: "settings.reload" })}
        >
          {t("reloadDeviceSettings")}
        </button>
      )}
      {issue && (
        <p className="action-error" role="alert">
          {issue}
        </p>
      )}
      {revision !== undefined && (
        <SettingsDialog
          title={t("resetDeviceSettings")}
          close={() => setRevision(undefined)}
          busy={busy}
          confirm={{
            cancelLabel: t("cancel"),
            disabled: resetDisabled,
            submit: () => void run({ type: "settings.reset", revision }),
          }}
        >
          <p>
            {t(
              desktop ? "resetDesktopSettingsHint" : "resetDeviceSettingsHint",
            )}
          </p>
        </SettingsDialog>
      )}
    </div>
  );
}
