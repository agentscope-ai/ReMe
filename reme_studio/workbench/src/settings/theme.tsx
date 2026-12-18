import { Check, Monitor, Moon, Palette, Sun } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import type { PreferenceControls } from "./fields.tsx";
import SettingsCard from "./card.tsx";

export default function ThemePicker({
  state,
  saving,
  run,
}: PreferenceControls) {
  const t = translator(state.settings.language);
  return (
    <SettingsCard
      icon={Palette}
      title={t("theme")}
      className="appearance-group"
    >
      <div className="theme-options" role="group" aria-label={t("theme")}>
        {(["light", "dark", "system"] as const).map((theme) => {
          const Icon =
            theme === "light" ? Sun : theme === "dark" ? Moon : Monitor;
          return (
            <button
              key={theme}
              type="button"
              aria-pressed={state.settings.theme === theme}
              disabled={saving}
              onClick={() => void run({ type: "settings.update", theme })}
            >
              <div className={`theme-preview ${theme}`} aria-hidden>
                <div className="mini-sidebar" />
                <div className="mini-content">
                  <i />
                  <i />
                  <i />
                </div>
                {state.settings.theme === theme && (
                  <span>
                    <Check size={12} />
                  </span>
                )}
              </div>
              <span>
                <Icon size={14} aria-hidden />
                {t(
                  theme === "system"
                    ? "systemTheme"
                    : theme === "light"
                      ? "lightTheme"
                      : "darkTheme",
                )}
              </span>
            </button>
          );
        })}
      </div>
    </SettingsCard>
  );
}
