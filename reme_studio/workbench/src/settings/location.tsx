import { useRef } from "react";
import { MapPin } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import type { LocationMode } from "../../../client/src/location.ts";
import NumberField from "../number-field.tsx";
import { Switch } from "../ui.tsx";
import type { PreferenceControls } from "./fields.tsx";
import SettingsCard from "./card.tsx";
import "./location.css";

export default function LocationPreferences({
  state,
  saving,
  run,
}: PreferenceControls) {
  const intervalInput = useRef<HTMLInputElement>(null);
  const location = state.location;
  const t = translator(state.settings.language);
  if (!location)
    return (
      <SettingsCard
        icon={MapPin}
        title={t("locationReporting")}
        description={t("locationUnsupported")}
      />
    );
  const { scope, mode, intervalMinutes, status, lastSent, queued, discarded } =
    location;
  const enabled = mode !== "off";
  const apply = (nextMode: LocationMode, minutes: number) =>
    run({
      type: "location.update",
      scope,
      mode: nextMode,
      intervalMinutes: minutes,
    });
  const hasStatus =
    status !== "idle" || queued > 0 || discarded > 0 || lastSent;

  return (
    <SettingsCard
      icon={MapPin}
      title={t("locationReporting")}
      description={t(
        mode === "query" ? "locationQuery" : "locationSettingsHint",
      )}
      className="location-settings"
      action={
        <Switch
          aria-label={t("locationReporting")}
          checked={enabled}
          disabled={saving}
          onMouseDown={(event) => {
            // Save any edit together with the toggle, without a separate blur update.
            if (document.activeElement === intervalInput.current)
              event.preventDefault();
          }}
          onCheckedChange={(checked) => {
            const input = intervalInput.current;
            const minutes =
              input?.value && input.validity.valid
                ? input.valueAsNumber
                : intervalMinutes;
            void apply(checked ? "interval" : "off", minutes);
          }}
        />
      }
    >
      {mode === "interval" && (
        <label className="setting-row">
          <strong>{t("locationSamplingInterval")}</strong>
          <NumberField
            key={JSON.stringify([scope, intervalMinutes])}
            ref={intervalInput}
            enterKeyHint="done"
            unit={t("durationMinutes")}
            min={1}
            max={1440}
            step={1}
            disabled={saving}
            defaultValue={intervalMinutes}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                event.currentTarget.blur();
              }
            }}
            onBlur={async (event) => {
              const input = event.currentTarget;
              if (input.disabled) return;
              const minutes = input.valueAsNumber;
              if (
                !input.value ||
                !input.validity.valid ||
                (minutes !== intervalMinutes &&
                  !(await apply("interval", minutes)))
              )
                input.value = String(intervalMinutes);
            }}
          />
        </label>
      )}
      {enabled && hasStatus && (
        <div className="location-status">
          {status === "permission" && (
            <div className="location-permission">
              <span>{t("locationPermission")}</span>
              <button
                type="button"
                className="secondary"
                disabled={saving}
                onClick={() => void apply(mode, intervalMinutes)}
              >
                {t("locationRetryPermission")}
              </button>
            </div>
          )}
          {status === "unavailable" && <p>{t("locationUnavailable")}</p>}
          {status === "retrying" && <p>{t("locationRetrying")}</p>}
          {queued > 0 && <p>{t("locationQueued", { count: queued })}</p>}
          {discarded > 0 && (
            <p>{t("locationDiscarded", { count: discarded })}</p>
          )}
          {lastSent && (
            <div className="location-last-sent">
              <span>{t("locationLastSent")}</span>
              <time dateTime={lastSent}>
                {new Date(lastSent).toLocaleString(
                  state.settings.language === "zh" ? "zh-CN" : "en",
                  { dateStyle: "medium", timeStyle: "short" },
                )}
              </time>
            </div>
          )}
        </div>
      )}
    </SettingsCard>
  );
}
