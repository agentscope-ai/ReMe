import { useEffect, useRef, type ReactNode } from "react";
import { X } from "lucide-react";
import { translator, type Language } from "../../../client/src/i18n.ts";

export default function MobileDrawer({
  id,
  title,
  language,
  open,
  onClose,
  children,
}: {
  id: string;
  title: string;
  language: Language;
  open: boolean;
  onClose: () => void;
  children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current!;
    if (open && !element.open) element.showModal();
    else if (!open && element.open) element.close();
  }, [open]);
  return (
    <dialog
      ref={dialog}
      id={id}
      className="mobile-drawer"
      aria-label={title}
      onClose={() => {
        if (!dialog.current?.open) onClose();
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget) dialog.current?.close();
      }}
    >
      <div className="mobile-drawer-content">
        <header className="mobile-drawer-heading">
          <h2>{title}</h2>
          <button
            type="button"
            className="icon-button"
            aria-label={translator(language)("hideSidebar")}
            onClick={() => dialog.current?.close()}
          >
            <X size={21} aria-hidden />
          </button>
        </header>
        <div className="mobile-drawer-navigation">{children}</div>
      </div>
    </dialog>
  );
}
