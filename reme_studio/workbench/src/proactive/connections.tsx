import { useEffect, useId, useRef, useState } from "react";
import { flowAnchor } from "./flow.ts";
import type { Connection } from "./topology.ts";

export type Pulse = {
  id: string;
  route: string;
  expires: number;
  delay: number;
  demo?: boolean;
};
type Point = { x: number; y: number };

/** Measure ports inside the canvas so wrapping, zoom and sidebar resizing stay aligned. */
export default function FlowConnections({
  routes,
  pulses,
  focused,
}: {
  routes: Connection[];
  pulses: Pulse[];
  focused: string | null;
}) {
  const root = useRef<SVGSVGElement>(null);
  const markerId = useId().replace(/:/g, "");
  const [points, setPoints] = useState<Record<string, Point>>({});
  const [horizontal, setHorizontal] = useState(false);
  const key = JSON.stringify(routes.map(({ id }) => id));
  useEffect(() => {
    const canvas = root.current!.parentElement!;
    const markers = [
      ...canvas.querySelectorAll<HTMLElement>("[data-flow-port]"),
    ];
    let frame = 0;
    const measure = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const origin = canvas.getBoundingClientRect();
        const sources = canvas.querySelector('[data-layer="sources"]');
        const runtimes = canvas.querySelector('[data-layer="runtimes"]');
        setHorizontal(
          Boolean(
            sources &&
            runtimes &&
            sources.getBoundingClientRect().right <
              runtimes.getBoundingClientRect().left,
          ),
        );
        const next = Object.fromEntries(
          markers.flatMap((marker) => {
            const bounds = marker.getBoundingClientRect();
            const row = marker.closest<HTMLElement>("[data-flow-row]");
            const clip = row?.getBoundingClientRect();
            const x = bounds.left + bounds.width / 2;
            if (clip && (x < clip.left || x > clip.right)) return [];
            return [
              [
                marker.dataset.flowPort!,
                flowAnchor(bounds, origin, {
                  width: canvas.offsetWidth,
                  height: canvas.offsetHeight,
                }),
              ],
            ];
          }),
        );
        setPoints((previous) =>
          JSON.stringify(previous) === JSON.stringify(next) ? previous : next,
        );
      });
    };
    const observer = new ResizeObserver(measure);
    observer.observe(canvas);
    markers.forEach((marker) => observer.observe(marker.parentElement!));
    const entered = (event: AnimationEvent) => {
      if (event.animationName === "flow-node-enter") measure();
    };
    canvas.addEventListener("scroll", measure, true);
    canvas.addEventListener("animationend", entered);
    measure();
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
      canvas.removeEventListener("scroll", measure, true);
      canvas.removeEventListener("animationend", entered);
    };
  }, [key]);
  const path = (route: Connection) => {
    const from = points[route.from],
      to = points[route.to];
    if (!from || !to) return null;
    if (["claim", "output", "process", "reminder"].includes(route.kind)) {
      return `M ${from.x} ${from.y} L ${to.x} ${to.y}`;
    }
    if (horizontal) {
      const mid = (from.x + to.x) / 2;
      return `M ${from.x} ${from.y} C ${mid} ${from.y}, ${mid} ${to.y}, ${to.x} ${to.y}`;
    }
    const mid = (from.y + to.y) / 2;
    return `M ${from.x} ${from.y} C ${from.x} ${mid}, ${to.x} ${mid}, ${to.x} ${to.y}`;
  };
  return (
    <svg className="flow-connections" ref={root} aria-hidden="true">
      <defs>
        <marker
          id={markerId}
          viewBox="0 0 8 8"
          refX="7"
          refY="4"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path
            d="M 1 1 L 7 4 L 1 7"
            fill="none"
            stroke="context-stroke"
            strokeWidth="1.4"
          />
        </marker>
      </defs>
      {routes.map((route) => {
        const d = path(route);
        if (!d) return null;
        const dimmed =
          focused !== null &&
          ![route.sourceId, route.agentName].includes(focused);
        return (
          <g
            key={route.id}
            data-kind={route.kind}
            data-time={route.time}
            data-enabled={route.enabled}
            data-dim={dimmed}
            data-highlight={focused !== null && !dimmed}
          >
            <path className="flow-wire" d={d} markerEnd={`url(#${markerId})`} />
            {pulses
              .filter((pulse) => pulse.route === route.id)
              .map((pulse) => (
                <path
                  key={pulse.id}
                  className="flow-wire-pulse"
                  data-demo={pulse.demo || undefined}
                  d={d}
                  pathLength="1"
                  style={{ animationDelay: `${pulse.delay}ms` }}
                />
              ))}
          </g>
        );
      })}
    </svg>
  );
}
