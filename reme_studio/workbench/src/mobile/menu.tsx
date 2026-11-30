import { useLayoutEffect, useRef } from "react";

export default function MobileMenu<T extends string>({
  label,
  items,
  value,
  onSelect,
  disabled = false,
}: {
  label: string;
  items: readonly { value: T; label: string }[];
  value: T;
  onSelect: (value: T) => void;
  disabled?: boolean;
}) {
  const root = useRef<HTMLElement>(null);
  const labels = items.map((item) => item.label).join("\0");
  useLayoutEffect(() => {
    const element = root.current!;
    const update = () => {
      const selected = element.querySelector<HTMLElement>(
        '[aria-current="page"]',
      );
      element.style.setProperty(
        "--menu-left",
        `${selected?.offsetLeft ?? 0}px`,
      );
      element.style.setProperty(
        "--menu-width",
        `${selected?.offsetWidth ?? 0}px`,
      );
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    return () => observer.disconnect();
  }, [value, labels]);
  return (
    <nav ref={root} className="mobile-section-menu" aria-label={label}>
      {items.map(({ value: id, label }) => (
        <button
          type="button"
          key={id}
          aria-current={id === value ? "page" : undefined}
          disabled={disabled}
          onClick={() => onSelect(id)}
        >
          <span>{label}</span>
        </button>
      ))}
    </nav>
  );
}
