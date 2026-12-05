import { useLayoutEffect, useRef } from "react";
import type { TimelineProps } from "../timeline.tsx";
import { useMobileContentMotion } from "./motion.ts";

export default function MobileTimeline({
  heading,
  list,
  detailKey,
  listKey,
  children,
  variant,
}: TimelineProps) {
  const listPane = useRef<HTMLDivElement>(null);
  const listScroll = useRef<HTMLDivElement>(null);
  const detail = useRef<HTMLDivElement>(null);
  const scrollTop = useRef(0);
  useMobileContentMotion(listPane, listKey ?? "", !detailKey);
  useMobileContentMotion(detail, detailKey ?? "", Boolean(detailKey));
  useLayoutEffect(() => {
    scrollTop.current = 0;
    if (listScroll.current) listScroll.current.scrollTop = 0;
  }, [listKey]);
  useLayoutEffect(() => {
    if (detailKey && detail.current) detail.current.scrollTop = 0;
    if (!detailKey && listScroll.current)
      listScroll.current.scrollTop = scrollTop.current;
  }, [detailKey]);
  return (
    <section
      className="timeline-pane mobile-timeline"
      data-variant={variant}
      data-detail={Boolean(detailKey)}
    >
      <div
        className="timeline-list-pane"
        ref={listPane}
        hidden={Boolean(detailKey)}
      >
        {heading}
        <div
          className="timeline-list-scroll"
          ref={listScroll}
          onScroll={(event) => {
            if (!detailKey) scrollTop.current = event.currentTarget.scrollTop;
          }}
        >
          {list}
        </div>
      </div>
      {detailKey && (
        <div className="timeline-detail-scroll" ref={detail}>
          {children}
        </div>
      )}
    </section>
  );
}
