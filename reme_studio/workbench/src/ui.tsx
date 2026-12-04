import * as SwitchPrimitive from "@radix-ui/react-switch";
import {
  useContext,
  useId,
  useLayoutEffect,
  useRef,
  type ComponentProps,
  type ReactNode,
} from "react";
import { useBackLayer, useMobileBack } from "./mobile/back-layers.tsx";
import { ChevronRight } from "lucide-react";
import { WorkspaceLayout } from "./workspace-titlebar.tsx";

// shadcn/ui-style composition: accessible primitives, styled by the local material tokens.
export function Switch(props: ComponentProps<typeof SwitchPrimitive.Root>) {
  return (
    <SwitchPrimitive.Root className="ui-switch" {...props}>
      <SwitchPrimitive.Thumb className="ui-switch-thumb" />
    </SwitchPrimitive.Root>
  );
}

/** One disclosure primitive for group and Agent menus; selection stays separate. */
export function Disclosure({
  label,
  open,
  onOpenChange,
  className,
  triggerClassName,
  summary,
  actions,
  children,
}: {
  label: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  className?: string;
  triggerClassName?: string;
  summary?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  const id = useId();
  const mobile = Boolean(useContext(WorkspaceLayout)?.mobile);
  return (
    <div className={className}>
      <div className="disclosure-heading">
        <button
          className={triggerClassName}
          aria-label={label}
          aria-expanded={open}
          aria-controls={id}
          onClick={() => onOpenChange(!open)}
        >
          <ChevronRight
            className="disclosure-chevron"
            size={13}
            style={{ rotate: open ? "90deg" : undefined }}
            aria-hidden
          />
          {summary}
        </button>
        {actions}
      </div>
      {mobile ? (
        <div
          id={id}
          className="mobile-disclosure"
          data-open={open}
          inert={!open}
        >
          <div>{children}</div>
        </div>
      ) : (
        open && <div id={id}>{children}</div>
      )}
    </div>
  );
}

export function SettingsDialog({
  title,
  children,
  close,
  busy = false,
  confirm,
}: {
  title: string;
  children: ReactNode;
  close: () => void;
  busy?: boolean;
  confirm?: { cancelLabel: string; disabled?: boolean; submit: () => void };
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const back = useMobileBack();
  const dismiss = () => {
    if (!busy && !dialog.current?.querySelector("fieldset:disabled")) close();
  };
  useBackLayer(true, "overlay", dismiss);
  const mobile = useContext(WorkspaceLayout)?.mobile || !!back;
  useLayoutEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);
  return (
    <dialog
      ref={dialog}
      className="settings-dialog"
      data-mobile={mobile || undefined}
      aria-label={title}
      onCancel={(event) => {
        event.preventDefault();
        if (back) back.back();
        else dismiss();
      }}
    >
      <h2>{title}</h2>
      {children}
      {confirm && (
        <footer>
          <button
            type="button"
            className="secondary"
            disabled={busy}
            onClick={close}
          >
            {confirm.cancelLabel}
          </button>
          <button
            type="button"
            className="primary destructive"
            disabled={busy || confirm.disabled}
            onClick={confirm.submit}
          >
            {title}
          </button>
        </footer>
      )}
    </dialog>
  );
}
