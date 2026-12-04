import { useEffect, useState } from "react";
import {
  ArrowUpRight,
  Check,
  CloudUpload,
  Monitor,
  Moon,
  Sun,
} from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import {
  dialogueSources,
  sleepDurations,
} from "../../../client/src/protocol.ts";
import { useHost } from "../host.ts";
import { Switch } from "../ui.tsx";
import type { PreferenceControls } from "../settings/fields.tsx";

export function DesktopAppearance({
  state,
  saving,
  run,
  windowTransparency,
}: PreferenceControls & { windowTransparency: boolean }) {
  const t = translator(state.settings.language);
  return (
    <>
      <div className="setting-group appearance-group">
        <h3>{t("theme")}</h3>
        <div className="theme-options" role="group" aria-label={t("theme")}>
          {(["light", "dark", "system"] as const).map((theme) => {
            const Icon =
              theme === "light" ? Sun : theme === "dark" ? Moon : Monitor;
            return (
              <button
                key={theme}
                aria-pressed={state.settings.theme === theme}
                disabled={saving}
                onClick={() => void run({ type: "settings.update", theme })}
              >
                <div className={`theme-preview ${theme}`}>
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
                  <Icon size={14} />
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
      </div>
      {windowTransparency && (
        <div className="setting-group">
          <div className="setting-row">
            <div>
              <h3>{t("transparentBackground")}</h3>
              <p>{t("transparentBackgroundHint")}</p>
            </div>
            <Switch
              aria-label={t("transparentBackground")}
              checked={state.settings.transparentBackground}
              disabled={saving}
              onCheckedChange={(transparentBackground) =>
                void run({
                  type: "settings.update",
                  transparentBackground,
                })
              }
            />
          </div>
        </div>
      )}
      <p className="settings-note">{t("shortcutHint")}</p>
    </>
  );
}

export function DialogueCollection({ state, saving, run }: PreferenceControls) {
  const { desktop: desktopControls } = useHost();
  if (!desktopControls || !state.collector) return null;
  const { available, phase, scope, sources } = state.collector;
  const t = translator(state.settings.language);
  const phaseLabel = {
    starting: "collectorStarting",
    running: "collectorRunning",
    retrying: "collectorRetrying",
  } as const;
  return (
    <section className="setting-group collector-settings">
      <header className="collector-header">
        <span className="collector-icon">
          <CloudUpload size={20} strokeWidth={1.7} aria-hidden />
        </span>
        <div>
          <h3>{t("localDialogueSources")}</h3>
          <p>{t(available ? "localDialogueHint" : "collectorUnavailable")}</p>
          {phase && (
            <p className="collector-phase" data-phase={phase} role="status">
              {t(phaseLabel[phase])}
            </p>
          )}
        </div>
      </header>
      {dialogueSources.map((source) => {
        const label = source === "codex" ? "Codex" : "Claude Code";
        return (
          <div className="setting-row collector-source" key={source}>
            <span>{label}</span>
            <Switch
              aria-label={label}
              checked={sources.includes(source)}
              disabled={saving || !available}
              onCheckedChange={(enabled) =>
                void run(() =>
                  desktopControls.setDialogueSource(scope, source, enabled),
                )
              }
            />
          </div>
        );
      })}
    </section>
  );
}

export function CompanionPreferences({
  state,
  saving,
  run,
  companionVisible,
}: PreferenceControls & { companionVisible: boolean }) {
  const { desktop: desktopControls } = useHost();
  const t = translator(state.settings.language);
  const [scale, setScale] = useState(state.settings.scale);
  useEffect(() => setScale(state.settings.scale), [state.settings.scale]);
  return (
    <>
      {desktopControls && (
        <>
          <div className="pet-preview">
            <img src={desktopControls.companionAvatar} alt="Remy" />
            <span>{t("companionCaption")}</span>
          </div>
          <div className="setting-group">
            <label className="setting-range">
              <span>
                {t("characterSize")}
                <strong>{Math.round(scale * 100)}%</strong>
              </span>
              <input
                type="range"
                min="0.7"
                max="1.5"
                step="0.05"
                aria-label={t("characterSize")}
                value={scale}
                onChange={(event) => setScale(Number(event.target.value))}
                onPointerUp={(event) =>
                  void run({
                    type: "settings.update",
                    scale: Number(event.currentTarget.value),
                  })
                }
                onKeyUp={(event) =>
                  void run({
                    type: "settings.update",
                    scale: Number(event.currentTarget.value),
                  })
                }
              />
            </label>
            <div className="setting-row">
              <div>
                <h3>{t("activityLevel")}</h3>
                <p>{t("activityLevelHint")}</p>
              </div>
              <select
                aria-label={t("activityLevel")}
                value={state.settings.activityLevel}
                disabled={saving}
                onChange={(event) =>
                  void run({
                    type: "settings.update",
                    activityLevel: event.target.value as
                      "calm" | "normal" | "lively",
                  })
                }
              >
                <option value="calm">{t("activityCalm")}</option>
                <option value="normal">{t("activityNormal")}</option>
                <option value="lively">{t("activityLively")}</option>
              </select>
            </div>
            <div className="setting-row">
              <div>
                <h3>{t("sleepAfter")}</h3>
                <p>{t("sleepAfterHint")}</p>
              </div>
              <select
                aria-label={t("sleepAfter")}
                value={state.settings.sleepMinutes}
                disabled={saving}
                onChange={(event) =>
                  void run({
                    type: "settings.update",
                    sleepMinutes: Number(event.target.value),
                  })
                }
              >
                {sleepDurations.map((minutes) => (
                  <option key={minutes} value={minutes}>
                    {minutes
                      ? t("sleepAfterMinutes", { minutes })
                      : t("sleepNever")}
                  </option>
                ))}
              </select>
            </div>
            <div className="setting-row">
              <div>
                <h3>{t("showPet")}</h3>
              </div>
              <Switch
                aria-label={t("showPet")}
                checked={companionVisible}
                disabled={saving}
                onCheckedChange={(visible) =>
                  void run(() => desktopControls.setCompanionVisible(visible))
                }
              />
            </div>
          </div>
          <button
            className="text-action"
            onClick={() => void run(desktopControls.resetCompanion)}
          >
            {t("resetPosition")}
            <ArrowUpRight size={14} />
          </button>
        </>
      )}
    </>
  );
}
