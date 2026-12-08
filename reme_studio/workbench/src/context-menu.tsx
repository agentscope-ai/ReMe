import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  type LucideIcon,
} from "lucide-react";
import "./context-menu.css";
import { useMobileLayout } from "./mobile/context.ts";
import { useMobileContentMotion } from "./mobile/motion.ts";
import { menuBounds } from "./context-menu-layout.ts";

import { useBackLayer } from "./mobile/back-layers.tsx";

export interface MenuItem {
  id: string;
  label: string;
  status?: string;
  icon?: LucideIcon;
  disabled?: boolean;
  checked?: boolean;
  children?: MenuItem[];
  select?: () => void;
}

export type MenuPosition = { x: number; y: number };

export default function ContextMenu({
  items,
  position,
  anchor,
  choiceLabel,
  open = true,
  size,
  onClose,
}: {
  items: MenuItem[];
  position?: MenuPosition;
  anchor?: HTMLButtonElement;
  choiceLabel?: string;
  open?: boolean;
  size?: { width: number; height: number };
  onClose: () => void;
}) {
  const inline = !position && !anchor;
  const [portal] = useState(() =>
    inline
      ? null
      : ((anchor ?? document.activeElement)?.closest("dialog[open]") ??
        document.body),
  );
  const mobile = Boolean(useMobileLayout());
  const x = position?.x ?? 0;
  const y = position?.y ?? 0;
  const root = useRef<HTMLDivElement>(null);
  const exit = useRef<Animation | null>(null);
  const trigger = useRef<HTMLElement | null>(null);
  const close = useRef(onClose);
  close.current = onClose;
  const [path, setPath] = useState<string[]>([]);
  useMobileContentMotion(root, JSON.stringify(path), mobile && open);
  const dismiss = () => {
    if (exit.current) return;
    const element = root.current;
    if (
      !mobile ||
      inline ||
      !element ||
      matchMedia("(prefers-reduced-motion: reduce)").matches
    ) {
      close.current();
      return;
    }
    element.inert = true;
    const animation = element.animate(
      [
        { opacity: getComputedStyle(element).opacity, scale: 1 },
        { opacity: 0, scale: 0.98, translate: "0 -3px" },
      ],
      { duration: 140, easing: "ease-out", fill: "forwards" },
    );
    exit.current = animation;
    void animation.finished.then(
      () => {
        if (exit.current === animation) close.current();
      },
      () => {},
    );
  };
  useEffect(() => {
    if (root.current) root.current.inert = false;
    return () => {
      exit.current?.cancel();
      exit.current = null;
    };
  }, [x, y, open]);
  const [viewport, setViewport] = useState(0);
  let page = items;
  let title = "";
  for (const id of path) {
    const parent = page.find((item) => item.id === id);
    if (!parent?.children) break;
    title = parent.label;
    page = parent.children;
  }
  useLayoutEffect(() => {
    if (open)
      trigger.current =
        anchor ?? (document.activeElement as HTMLElement | null);
  }, [anchor, open]);
  useLayoutEffect(() => {
    const element = root.current;
    if (inline || !open || !element) return;
    element.showPopover();
    return () => element.hidePopover();
  }, [inline, open]);
  useLayoutEffect(() => {
    const element = root.current;
    if (!element || inline) return;
    const view = window.visualViewport;
    const style = getComputedStyle(document.documentElement);
    const safe = (side: string) =>
      mobile
        ? parseFloat(style.getPropertyValue(`--mobile-safe-${side}`)) || 0
        : 0;
    const {
      left: minX,
      top: minY,
      width,
      height,
    } = menuBounds(
      {
        left: view?.offsetLeft ?? 0,
        top: view?.offsetTop ?? 0,
        width: view?.width ?? innerWidth,
        height: view?.height ?? innerHeight,
      },
      { width: innerWidth, height: innerHeight },
      {
        top: safe("top"),
        right: safe("right"),
        bottom: safe("bottom"),
        left: safe("left"),
      },
    );
    element.style.maxWidth = `${width}px`;
    element.style.maxHeight = `${Math.min(size?.height ?? 380, height)}px`;
    const field = anchor?.getBoundingClientRect();
    if (field)
      element.style.width = `${Math.min(width, size?.width ?? field.width)}px`;
    const bounds = element.getBoundingClientRect();
    const below = field ? field.bottom + 6 : y;
    const top =
      field &&
      below + bounds.height > minY + height &&
      field.top - minY > minY + height - field.bottom
        ? field.top - bounds.height - 6
        : below;
    const left =
      field && size?.width ? field.right - bounds.width : (field?.left ?? x);
    element.style.left = `${Math.max(minX, Math.min(left, minX + width - bounds.width))}px`;
    const offset = Math.max(minY, Math.min(top, minY + height - bounds.height));
    element.style.top = `${offset}px`;
    element.toggleAttribute("data-above", !!field && offset < field.top);
  }, [anchor, inline, mobile, x, y, size?.width, size?.height, path, viewport]);
  useLayoutEffect(() => {
    const element = root.current;
    if (!element || !open) return;
    const first =
      element.querySelector<HTMLButtonElement>(
        '[role="menuitemradio"][aria-checked="true"]',
      ) ?? element.querySelector<HTMLButtonElement>("button:not(:disabled)");
    (first ?? element).focus({ preventScroll: !inline });
    if (
      !inline &&
      first &&
      first.offsetTop + first.offsetHeight > element.clientHeight
    )
      element.scrollTop = first.offsetTop;
  }, [inline, open, x, y, path]);
  useEffect(() => {
    if (!open) return;
    const source = trigger.current;
    const outside = (event: Event) => {
      const target = event.target as Node;
      if (
        !root.current?.contains(target) &&
        !((inline || anchor) && source?.contains(target))
      )
        dismiss();
    };
    const blur = () => dismiss();
    const resize = () => setViewport((value) => value + 1);
    const scroll = (event: Event) => {
      if (!root.current?.contains(event.target as Node)) dismiss();
    };
    const observer = anchor && new ResizeObserver(resize);
    if (anchor) {
      document.addEventListener("scroll", scroll, true);
      observer?.observe(anchor);
      if (root.current) observer?.observe(root.current);
    }
    const view = window.visualViewport;
    // Dismiss inline menus at click time so rows stay in place while targeting them.
    const outsideEvent = inline ? "click" : "pointerdown";
    document.addEventListener(outsideEvent, outside, inline);
    if (inline) document.addEventListener("contextmenu", outside, true);
    if (!inline) {
      window.addEventListener("blur", blur);
      window.addEventListener("resize", resize);
      view?.addEventListener("resize", resize);
      view?.addEventListener("scroll", resize);
    }
    return () => {
      document.removeEventListener(outsideEvent, outside, inline);
      observer?.disconnect();
      if (anchor) document.removeEventListener("scroll", scroll, true);
      if (inline) document.removeEventListener("contextmenu", outside, true);
      if (!inline) {
        window.removeEventListener("blur", blur);
        window.removeEventListener("resize", resize);
        view?.removeEventListener("resize", resize);
        view?.removeEventListener("scroll", resize);
      }
      if (
        document.hasFocus() &&
        source?.isConnected &&
        (document.activeElement === document.body ||
          root.current?.contains(document.activeElement))
      )
        source.focus({ preventScroll: true });
    };
  }, [anchor, inline, open]);
  const back = () => {
    if (path.length) setPath(path.slice(0, -1));
    else dismiss();
  };
  useBackLayer(open, "menu", back);
  const menu = (
    <div
      ref={root}
      className="context-menu"
      popover={inline ? undefined : "manual"}
      data-inline={inline || undefined}
      style={size ? { width: size.width } : undefined}
      role="menu"
      aria-label={choiceLabel}
      data-choice={choiceLabel ? "" : undefined}
      tabIndex={-1}
      data-interactive
      onContextMenu={(event) => event.preventDefault()}
      onKeyDown={(event) => {
        if (event.key === "Escape" || event.key === "ArrowLeft") {
          event.preventDefault();
          back();
        } else if (event.key === "ArrowRight") {
          const button = document.activeElement;
          if (
            button instanceof HTMLButtonElement &&
            button.getAttribute("aria-haspopup") === "menu"
          ) {
            event.preventDefault();
            button.click();
          }
        } else if (
          ["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)
        ) {
          event.preventDefault();
          const buttons = [
            ...root.current!.querySelectorAll<HTMLButtonElement>(
              "button:not(:disabled)",
            ),
          ];
          const current = buttons.indexOf(
            document.activeElement as HTMLButtonElement,
          );
          const index =
            event.key === "Home"
              ? 0
              : event.key === "End"
                ? buttons.length - 1
                : (current +
                    (event.key === "ArrowDown" ? 1 : -1) +
                    buttons.length) %
                  buttons.length;
          buttons[index]?.focus();
          buttons[index]?.scrollIntoView({ block: "nearest" });
        } else if (event.key === "Tab") dismiss();
      }}
    >
      {path.length > 0 && (
        <button
          className="context-menu-back"
          role="menuitem"
          onClick={() => setPath(path.slice(0, -1))}
        >
          <ChevronLeft size={14} />
          <span className="context-menu-label">{title}</span>
        </button>
      )}
      {page.map(({ icon: Icon, ...item }) => (
        <button
          key={item.id}
          role={
            choiceLabel
              ? "menuitemradio"
              : item.checked === undefined
                ? "menuitem"
                : "menuitemcheckbox"
          }
          data-menu-id={item.id}
          aria-checked={item.checked}
          aria-haspopup={item.children ? "menu" : undefined}
          disabled={item.disabled}
          onClick={() => {
            if (item.children) setPath([...path, item.id]);
            else {
              if (!inline) dismiss();
              item.select?.();
            }
          }}
        >
          {(Icon ||
            (!choiceLabel && (!inline || item.checked !== undefined))) && (
            <span className="context-menu-icon" aria-hidden>
              {item.checked && !choiceLabel ? (
                <Check size={13} />
              ) : (
                Icon && <Icon size={14} strokeWidth={1.75} />
              )}
            </span>
          )}
          <span className="context-menu-label">{item.label}</span>
          {choiceLabel && item.checked && <Check size={16} aria-hidden />}
          {item.status && (
            <span className="context-menu-status">{item.status}</span>
          )}
          {item.children && <ChevronRight size={13} />}
        </button>
      ))}
    </div>
  );
  return inline ? (
    <div
      className="context-menu-disclosure"
      data-open={open || undefined}
      inert={!open}
    >
      {menu}
    </div>
  ) : (
    createPortal(menu, portal!)
  );
}
