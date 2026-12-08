import { useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, X } from "lucide-react";
import { translator } from "../../../client/src/i18n.ts";
import SplitPane from "./split-pane.tsx";
import type { TimelineProps } from "../timeline.tsx";
const detailTransitionMs = 250;
export default function DesktopTimeline({
  name,
  variant,
  language,
  heading,
  list,
  listKey,
  detailKey,
  onClose,
  children,
}: TimelineProps) {
  const t = translator(language);
  const listRef = useRef<HTMLDivElement>(null);
  const detailRef = useRef<HTMLDivElement>(null);
  const back = useRef<HTMLButtonElement>(null);
  const scrollTop = useRef(0);
  const opener = useRef<HTMLElement | null>(null);
  const open = Boolean(detailKey);
  const [lastDetail, setLastDetail] = useState<ReactNode>();
  useLayoutEffect(() => {
    if (open) setLastDetail(children);
  }, [open, children]);
  useLayoutEffect(() => {
    if (open) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setLastDetail(undefined);
      return;
    }
    const timer = window.setTimeout(
      () => setLastDetail(undefined),
      detailTransitionMs,
    );
    return () => window.clearTimeout(timer);
  }, [open]);
  const wasOpen = useRef(false);
  useLayoutEffect(() => {
    scrollTop.current = 0;
    if (listRef.current) listRef.current.scrollTop = 0;
  }, [listKey]);
  useLayoutEffect(() => {
    const listElement = listRef.current;
    if (detailKey) {
      if (detailRef.current) detailRef.current.scrollTop = 0;
      if (back.current?.getClientRects().length) back.current.focus();
    } else if (wasOpen.current && listElement) {
      listElement.scrollTop = scrollTop.current;
      opener.current?.focus({ preventScroll: true });
    }
    wasOpen.current = Boolean(detailKey);
  }, [detailKey]);
  return (
    <section
      className="timeline-pane"
      data-variant={variant}
      data-detail={open}
      style={
        {
          "--timeline-duration": `${detailTransitionMs}ms`,
        } as React.CSSProperties
      }
    >
      <SplitPane
        key={name}
        name={name}
        language={language}
        className="timeline-split"
        defaultWidth={360}
        defaultRatio={0.5}
        minWidth={250}
        maxWidth={Infinity}
        minContentWidth={320}
        resizeLabel={t("resizeResourceList")}
        sidebar={
          <div className="timeline-list-pane">
            {heading}
            <div
              className="timeline-list-scroll"
              ref={listRef}
              onScroll={(event) => {
                if (event.currentTarget.getClientRects().length)
                  scrollTop.current = event.currentTarget.scrollTop;
              }}
              onFocusCapture={(event) => {
                opener.current = event.target;
              }}
            >
              {list}
            </div>
          </div>
        }
      >
        <div className="timeline-detail-pane" inert={!open}>
          {onClose && (open || lastDetail != null) && (
            <div className="timeline-detail-nav">
              <button
                type="button"
                ref={back}
                className="text-action timeline-back"
                onClick={onClose}
              >
                <ArrowLeft size={15} aria-hidden />
                {t("backToList")}
              </button>
              <button
                type="button"
                className="icon-button timeline-close"
                aria-label={t("closeDetails")}
                title={t("closeDetails")}
                onClick={onClose}
              >
                <X size={16} aria-hidden />
              </button>
            </div>
          )}
          <div ref={detailRef} className="timeline-detail-scroll">
            {open ? children : lastDetail}
          </div>
        </div>
      </SplitPane>
    </section>
  );
}
