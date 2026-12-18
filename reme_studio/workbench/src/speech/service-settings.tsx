import { Cable, Mic, Volume2 } from "lucide-react";
import type { ReactNode } from "react";
import type {
  SpeechCapabilities,
  SpeechValues,
} from "../../../client/src/backend.ts";
import { translator, type Language } from "../../../client/src/i18n.ts";
import TextField from "../backend-field.tsx";
import { Switch } from "../ui.tsx";
import SettingsCard from "../settings/card.tsx";
import "./settings.css";

export default function SpeechServiceSettings({
  language,
  config,
  draft,
  apiKey,
  onKeyChange,
  onChange,
  onReset,
  apiKeyAction,
}: {
  language: Language;
  config: SpeechCapabilities;
  draft: SpeechValues;
  apiKey: string;
  onKeyChange: (value: string) => void;
  onChange: <K extends keyof SpeechValues>(
    field: K,
    value: SpeechValues[K],
  ) => void;
  onReset: () => void;
  apiKeyAction?: ReactNode;
}) {
  const t = translator(language);
  const enabled = draft.asr_enabled || draft.tts_enabled;
  const field = (
    name: "asr_model" | "tts_model" | "tts_voice",
    label: "backendAsrModel" | "backendTtsModel" | "backendTtsVoice",
  ) => (
    <TextField
      label={t(label)}
      value={draft[name]}
      placeholder={t("backendInherited")}
      language={language}
      showOptional={false}
      onChange={(value) => onChange(name, value)}
    />
  );
  return (
    <>
      <div className="settings-section-title">
        <h3>{t("backendSpeechGroup")}</h3>
        <p>{t("backendSpeechHint")}</p>
      </div>
      {!config.asr_available && !config.tts_available && (
        <p className="settings-note">{t("backendSpeechCli")}</p>
      )}
      <div className="speech-services">
        {(
          [
            [
              "asr",
              "voiceInput",
              "speechRecognitionHint",
              "backendEnableAsr",
              Mic,
            ],
            [
              "tts",
              "voicePlayback",
              "speechSynthesisHint",
              "backendEnableTts",
              Volume2,
            ],
          ] as const
        ).map(
          ([kind, label, hint, action, Icon]) =>
            config[`${kind}_available`] && (
              <section className="speech-service" key={kind}>
                <div className="speech-service-heading">
                  <span className="speech-service-icon">
                    <Icon size={18} aria-hidden />
                  </span>
                  <div>
                    <h3>{t(label)}</h3>
                    <p>{t(hint)}</p>
                  </div>
                  <Switch
                    aria-label={t(action)}
                    checked={draft[`${kind}_enabled`]}
                    onCheckedChange={(value) =>
                      onChange(`${kind}_enabled`, value)
                    }
                  />
                </div>
                <div className="speech-service-fields">
                  {kind === "asr" ? (
                    field("asr_model", "backendAsrModel")
                  ) : (
                    <>
                      {field("tts_model", "backendTtsModel")}
                      {field("tts_voice", "backendTtsVoice")}
                    </>
                  )}
                </div>
              </section>
            ),
        )}
      </div>
      {(config.asr_available || config.tts_available) && (
        <SettingsCard
          icon={Cable}
          title={t("speechConnection")}
          className="speech-connection"
          action={
            <button
              type="button"
              className="subtle speech-reset"
              onClick={onReset}
            >
              {t("backendResetSpeech")}
            </button>
          }
        >
          <div className="settings-card-fields" data-columns="2">
            <TextField
              label={t("backendDashscopeKey")}
              value={apiKey}
              type="password"
              required={enabled}
              configured={config.dashscope_api_key_set}
              language={language}
              showOptional={false}
              actions={apiKeyAction}
              hint={
                config.dashscope_api_key_set && !apiKey
                  ? `${t("savedSecretHint")} · ${t("backendSpeechKeyHint")}`
                  : t("backendSpeechKeyHint")
              }
              onChange={onKeyChange}
            />
            <TextField
              label={t("backendSpeechUrl")}
              value={draft.speech_base_url}
              type="url"
              placeholder={t("backendInherited")}
              language={language}
              showOptional={false}
              hint={t("backendSpeechUrlHint")}
              onChange={(value) => onChange("speech_base_url", value)}
            />
          </div>
        </SettingsCard>
      )}
    </>
  );
}
