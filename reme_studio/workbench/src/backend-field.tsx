import { useId } from "react";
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
}) {
  const t = translator(language);
  const id = useId();
  const input = {
    id,
    value: value ?? "",
    required: required && !configured,
    placeholder,
  };
  return (
    <div className="backend-field">
      <label htmlFor={id}>
        {label}
        <span className="backend-field-rule" aria-hidden>
          {t(required ? "backendRequired" : "backendOptional")}
        </span>
      </label>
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
          onChange={(event) => onChange(event.target.value)}
        />
      )}
      {hint && <span className="settings-note">{hint}</span>}
    </div>
  );
}
