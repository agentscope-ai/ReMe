import { useEffect, useRef, useState } from "react";
import {
  flowAnchor,
  relayTiming,
  transferOrigin,
  type Flight,
} from "./flow.ts";

/** One measured track serves desktop columns and the mobile vertical layout. */
export default function FlowTransfers({ flights }: { flights: Flight[] }) {
  const root = useRef<HTMLDivElement>(null);
  const [anchors, setAnchors] = useState<{ x: number; y: number }[]>([]);
  useEffect(() => {
    const stage = root.current!.parentElement!;
    const markers = [
      ...stage.querySelectorAll<HTMLElement>(".flow-stage-anchor"),
    ];
    const measure = () => {
      const origin = stage.getBoundingClientRect();
      const next = markers.map((marker) =>
        flowAnchor(marker.getBoundingClientRect(), origin, {
          width: stage.offsetWidth,
          height: stage.offsetHeight,
        }),
      );
      setAnchors((previous) =>
        next.every(
          (point, index) =>
            point.x === previous[index]?.x && point.y === previous[index]?.y,
        )
          ? previous
          : next,
      );
    };
    const observer = new ResizeObserver(measure);
    observer.observe(stage);
    stage
      .querySelectorAll(".flow-node")
      .forEach((card) => observer.observe(card));
    measure();
    return () => observer.disconnect();
  }, []);
  const track = (from: number, to: number) =>
    `M ${anchors[from].x} ${anchors[from].y} L ${anchors[to].x} ${anchors[to].y}`;
  return (
    <div className="flow-transfers" ref={root} aria-hidden>
      {anchors.length === 5 && (
        <>
          <svg className="flow-timeline">
            <path className="flow-timeline-track" d={track(0, 4)} />
            {flights.map((flight) => {
              const from = transferOrigin(flight.edge);
              const start = anchors[from];
              const end = anchors[from + 1];
              return (
                <g
                  className="flow-timeline-pings"
                  key={flight.action.id}
                  data-time={flight.time}
                >
                  <path
                    className="flow-timeline-route"
                    d={track(from, from + 1)}
                    style={{
                      animationDelay: `${flight.delay + relayTiming.depart}ms`,
                    }}
                  />
                  <circle
                    className="flow-timeline-ping"
                    cx={start.x}
                    cy={start.y}
                    r={9}
                    style={{ animationDelay: `${flight.delay}ms` }}
                  />
                  <circle
                    className="flow-timeline-ping"
                    cx={end.x}
                    cy={end.y}
                    r={9}
                    style={{
                      animationDelay: `${flight.delay + relayTiming.arrive}ms`,
                    }}
                  />
                </g>
              );
            })}
          </svg>
          {flights.map((flight) => {
            const from = transferOrigin(flight.edge);
            return (
              <span
                className="flow-comet"
                key={flight.action.id}
                data-time={flight.time}
                style={{
                  offsetPath: `path("${track(from, from + 1)}")`,
                  animationDelay: `${flight.delay + relayTiming.depart}ms`,
                  animationDuration: `${relayTiming.arrive - relayTiming.depart}ms`,
                }}
              />
            );
          })}
        </>
      )}
    </div>
  );
}
