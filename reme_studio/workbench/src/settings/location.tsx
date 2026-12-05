import { translator } from "../../../client/src/i18n.ts";
import type { LocationMode } from "../../../client/src/location.ts";
import SelectField from "../select-field.tsx";
import type { PreferenceControls } from "./fields.tsx";

export default function LocationPreferences({
  state,
  saving,
  run,
}: PreferenceControls) {
  const location = state.location;
  const t = translator(state.settings.language);
  if (!location)
    return <p className="settings-note">{t("locationUnsupported")}</p>;
  const { scope, mode, intervalMinutes, status, lastSent, queued, discarded } =
    location;
  const apply = (nextMode: LocationMode, minutes: number) =>
    run({
      type: "location.update",
      scope,
      mode: nextMode,
      intervalMinutes: minutes,
    });
  const endpoint = state.settings.endpoint;
  const name = state.connections[endpoint]?.name || endpoint;
  return (
    <div className="setting-group">
      <div className="setting-row">
        <div>
          <h3>{t("locationSettings")}</h3>
          <p title={endpoint}>{t("reportingDestination", { name })}</p>
        </div>
        <SelectField
          label={t("locationSettings")}
          value={mode}
          disabled={saving}
          options={[
            { value: "off", label: t("settingsOff") },
            { value: "query", label: t("locationQuery") },
            { value: "interval", label: t("locationInterval") },
          ]}
          onChange={(value) =>
            void apply(value as LocationMode, intervalMinutes)
          }
        />
      </div>
      {mode === "interval" && (
        <label className="setting-row">
          <strong>{t("locationIntervalMinutes")}</strong>
          <input
            key={scope + intervalMinutes}
            type="number"
            min={1}
            max={1440}
            step={1}
            disabled={saving}
            defaultValue={intervalMinutes}
            onBlur={(event) => {
              const input = event.currentTarget;
              if (!input.checkValidity() || !input.value)
                input.value = String(intervalMinutes);
              else if (input.valueAsNumber !== intervalMinutes)
                void apply(mode, input.valueAsNumber);
            }}
          />
        </label>
      )}
      {status === "permission" && mode !== "off" && (
        <div className="setting-row">
          <p>{t("locationPermission")}</p>
          <button
            type="button"
            disabled={saving}
            onClick={() => void apply(mode, intervalMinutes)}
          >
            {t("locationRetryPermission")}
          </button>
        </div>
      )}
      {status === "unavailable" && mode !== "off" && (
        <p>{t("locationUnavailable")}</p>
      )}
      {status === "retrying" && <p>{t("locationRetrying")}</p>}
      {queued > 0 && <p>{t("locationQueued", { count: queued })}</p>}
      {discarded > 0 && mode !== "off" && (
        <p>{t("locationDiscarded", { count: discarded })}</p>
      )}
      {lastSent && (
        <p>
          {t("locationLastSent", {
            time: new Date(lastSent).toLocaleString(
              state.settings.language === "zh" ? "zh-CN" : "en",
            ),
          })}
        </p>
      )}
    </div>
  );
}
