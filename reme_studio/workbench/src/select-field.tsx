import { useLayoutEffect, useState } from "react";
import { ChevronDown } from "lucide-react";
import ContextMenu from "./context-menu.tsx";
import { useMobileBack } from "./mobile/back-layers.tsx";
import { useMobileLayout } from "./mobile/context.ts";

export default function SelectField<T extends string>({
  id,
  label,
  value,
  options,
  disabled,
  onOpen,
  onChange,
}: {
  id?: string;
  label: string;
  value: T;
  options: readonly { value: T; label: string }[];
  disabled?: boolean;
  onOpen?: () => void;
  onChange: (value: T) => void;
}) {
  const mobile = useMobileLayout();
  const back = useMobileBack();
  const [anchor, setAnchor] = useState<HTMLButtonElement>();
  useLayoutEffect(() => {
    if (disabled || !back || anchor?.closest("[inert], [hidden]")) {
      setAnchor(undefined);
    }
  }, [anchor, back, disabled]);
  const selected = options.find((option) => option.value === value);
  if (!mobile) {
    return (
      <select
        id={id}
        aria-label={label}
        value={value}
        disabled={disabled}
        onFocus={onOpen}
        onPointerDown={onOpen}
        onChange={(event) => onChange(event.currentTarget.value as T)}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    );
  }
  const open = (button: HTMLButtonElement) => {
    if (anchor) {
      setAnchor(undefined);
      return;
    }
    onOpen?.();
    setAnchor(button);
  };
  return (
    <>
      <button
        id={id}
        className="mobile-select"
        type="button"
        aria-label={selected ? `${label} · ${selected.label}` : label}
        aria-haspopup="menu"
        aria-expanded={!!anchor}
        disabled={disabled}
        onClick={(event) => open(event.currentTarget)}
        onKeyDown={(event) => {
          if (
            !anchor &&
            (event.key === "ArrowDown" || event.key === "ArrowUp")
          ) {
            event.preventDefault();
            open(event.currentTarget);
          }
        }}
      >
        <span>{selected?.label}</span>
        <ChevronDown size={14} aria-hidden />
      </button>
      {anchor && !disabled && (
        <ContextMenu
          anchor={anchor}
          choiceLabel={label}
          size={{ width: Math.max(anchor.offsetWidth, 196), height: 320 }}
          onClose={() => setAnchor(undefined)}
          items={options.map((option) => ({
            id: option.value,
            label: option.label,
            checked: option.value === value,
            select: () => {
              if (option.value !== value) onChange(option.value);
            },
          }))}
        />
      )}
    </>
  );
}
