import { useEffect, useRef, useState } from "react";
import { Eye, EyeOff } from "lucide-react";
import { translator, type Language } from "../../client/src/i18n.ts";

type Props = {
  id: string;
  name?: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  required?: boolean;
  language: Language;
  configured?: boolean;
  "aria-invalid"?: boolean;
  "aria-describedby"?: string;
};

export default function SecretInput({
  language,
  configured,
  placeholder,
  value,
  onChange,
  ...input
}: Props) {
  const t = translator(language);
  const ref = useRef<HTMLInputElement>(null);
  const [revealed, setRevealed] = useState(false);
  const hasDraft = value !== "";
  useEffect(() => {
    setRevealed(false);
    if (!hasDraft) return;
    const form = ref.current?.form;
    const hide = () => setRevealed(false);
    form?.addEventListener("submit", hide);
    return () => form?.removeEventListener("submit", hide);
  }, [hasDraft]);
  const visible = revealed && hasDraft;
  const action = t(visible ? "hideSecret" : "showSecret");
  const Icon = visible ? EyeOff : Eye;
  return (
    <div className="secret-input">
      <input
        {...input}
        ref={ref}
        type={visible ? "text" : "password"}
        value={value}
        placeholder={configured ? "***" : placeholder}
        aria-description={configured ? t("savedSecretHint") : undefined}
        autoComplete="off"
        autoCapitalize="none"
        autoCorrect="off"
        spellCheck={false}
        onChange={(event) => onChange(event.target.value)}
      />
      {hasDraft && (
        <button
          type="button"
          className="icon-button"
          aria-label={action}
          aria-controls={input.id}
          title={action}
          onClick={() => setRevealed(!visible)}
        >
          <Icon size={17} aria-hidden />
        </button>
      )}
    </div>
  );
}
