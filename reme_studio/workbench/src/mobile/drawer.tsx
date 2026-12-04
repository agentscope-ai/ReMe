import { useLayoutEffect, useRef, type ReactNode } from "react";
import { useBackLayer } from "./back-layers.tsx";
import { X } from "lucide-react";

export default function MobileDrawer({
  id,
  title,
  closeLabel,
  open,
  onClose,
  children,
}: {
  id: string;
  title: string;
  closeLabel: string;
  open: boolean;
  onClose: () => void;
  children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useBackLayer(open, "overlay", () => dialog.current?.close());
  const titleId = `${id}-title`;
  useLayoutEffect(() => {
    const element = dialog.current!;
    if (open && !element.open) {
      element.showModal();
      if (!element.contains(document.activeElement))
        element.focus({ preventScroll: true });
    } else if (!open && element.open) element.close();
  }, [open]);
  return (
    <dialog
      ref={dialog}
      id={id}
      className="mobile-drawer"
      aria-labelledby={titleId}
      inert={!open}
      onClose={(event) => {
        if (open && !event.currentTarget.open) onClose();
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget) event.currentTarget.close();
      }}
    >
      <div className="mobile-drawer-content">
        <header className="mobile-drawer-heading">
          <h2 id={titleId}>{title}</h2>
          <button
            type="button"
            className="icon-button"
            aria-label={closeLabel}
            onClick={() => dialog.current?.close()}
          >
            <X size={20} aria-hidden />
          </button>
        </header>
        {children}
      </div>
    </dialog>
  );
}
