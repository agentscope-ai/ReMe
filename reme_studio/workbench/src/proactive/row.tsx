import { useEffect, useRef, useState, type ReactNode } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { translator, type Language } from "../../../client/src/i18n.ts";

type HeadingProps = {
  number: string;
  title: string;
  caption: string;
  count?: number;
};

export function LayerHeading({
  number,
  title,
  caption,
  count,
  controls,
}: HeadingProps & { controls?: ReactNode }) {
  return (
    <header className="flow-layer-heading">
      <span className="flow-layer-number">{number}</span>
      <h2>{title}</h2>
      {count !== undefined && <span className="flow-layer-count">{count}</span>}
      <p>{caption}</p>
      {controls}
    </header>
  );
}

/** Keep each layer on one row, with touch, keyboard and mouse navigation. */
export default function FlowRow({
  children,
  className,
  language,
  ...heading
}: HeadingProps & {
  children: ReactNode;
  className: string;
  language: Language;
}) {
  const row = useRef<HTMLDivElement>(null);
  const t = translator(language);
  const [scroll, setScroll] = useState({ before: false, after: false });
  const update = () => {
    const element = row.current;
    if (!element) return;
    const next = {
      before: element.scrollLeft > 2,
      after: element.scrollLeft + element.clientWidth < element.scrollWidth - 2,
    };
    setScroll((previous) =>
      previous.before === next.before && previous.after === next.after
        ? previous
        : next,
    );
  };
  useEffect(() => {
    const observer = new ResizeObserver(update);
    observer.observe(row.current!);
    update();
    return () => observer.disconnect();
  }, [heading.count]);
  const move = (direction: number) =>
    row.current?.scrollBy({
      left: direction * row.current.clientWidth * 0.8,
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches
        ? "auto"
        : "smooth",
    });
  return (
    <>
      <LayerHeading
        {...heading}
        controls={
          (scroll.before || scroll.after) && (
            <div className="flow-row-controls">
              <button
                type="button"
                disabled={!scroll.before}
                aria-label={t("flowScrollBack", { name: heading.title })}
                onClick={() => move(-1)}
              >
                <ChevronLeft size={13} />
              </button>
              <button
                type="button"
                disabled={!scroll.after}
                aria-label={t("flowScrollForward", { name: heading.title })}
                onClick={() => move(1)}
              >
                <ChevronRight size={13} />
              </button>
            </div>
          )
        }
      />
      <div
        className={className}
        data-flow-row
        tabIndex={0}
        title={t("flowScrollHint")}
        ref={row}
        onScroll={update}
      >
        {children}
      </div>
    </>
  );
}
