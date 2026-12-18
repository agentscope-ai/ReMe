import { useId, type ReactNode } from "react";
import { translator, type Language } from "../../client/src/i18n.ts";
import SecretInput from "./secret-input.tsx";

export default function TextField({
  label,
  value,
  onChange,
  required = false,
  hint,
  type = "text",
  configured = false,
  placeholder,
  language,
  showOptional = true,
  actions,
}: {
  label: string;
  value: string | null;
  onChange: (value: string) => void;
  required?: boolean;
  hint?: string;
  type?: string;
  configured?: boolean;
  placeholder?: string;
  language: Language;
  showOptional?: boolean;
  actions?: ReactNode;
}) {
  const t = translator(language);
  const id = useId();
  const input = {
    id,
    value: value ?? "",
    required: required && !configured,
    placeholder,
    "aria-describedby": hint ? `${id}-hint` : undefined,
  };
  return (
    <div className="backend-field">
      <div className="backend-field-heading">
        <label htmlFor={id}>
          {label}
          {(required || showOptional) && (
            <span className="backend-field-rule" aria-hidden>
              {t(required ? "backendRequired" : "backendOptional")}
            </span>
          )}
        </label>
        {actions}
      </div>
      {type === "password" ? (
        <SecretInput
          {...input}
          language={language}
          configured={configured}
          onChange={onChange}
        />
      ) : (
        <input
          {...input}
          type={type}
          autoCapitalize="none"
          autoCorrect="off"
          spellCheck={false}
          onChange={(event) => onChange(event.target.value)}
        />
      )}
      {hint && (
        <span id={`${id}-hint`} className="settings-note">
          {hint}
        </span>
      )}
    </div>
  );
}
