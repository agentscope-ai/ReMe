import { useRef } from "react";
import { Search, X } from "lucide-react";
import { type Language, translator } from "../../client/src/i18n.ts";
import { useMobileLayout } from "./mobile/context.ts";
import "./search-field.css";

export default function SearchField({
  label,
  language,
  value,
  disabled,
  onChange,
  onSearch,
  onSubmit,
}: {
  label: string;
  language: Language;
  value: string;
  disabled?: boolean;
  onChange: (value: string) => void;
  onSearch: (query: string) => void;
  onSubmit?: () => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const mobile = useMobileLayout();
  const t = translator(language);
  return (
    <form
      className="search-field"
      role="search"
      aria-label={label}
      onSubmit={(event) => {
        event.preventDefault();
        onSearch(value.trim());
        if (mobile) input.current?.blur();
        onSubmit?.();
      }}
    >
      <button type="submit" aria-label={t("searchAction")} disabled={disabled}>
        <Search size={17} aria-hidden />
      </button>
      <input
        ref={input}
        type="search"
        enterKeyHint="search"
        autoComplete="off"
        aria-label={label}
        placeholder={label}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(event.currentTarget.value)}
      />
      {value && !disabled && (
        <button
          type="button"
          aria-label={t("clearSearch")}
          onClick={() => {
            onChange("");
            onSearch("");
            input.current?.focus();
          }}
        >
          <X size={16} aria-hidden />
        </button>
      )}
    </form>
  );
}
