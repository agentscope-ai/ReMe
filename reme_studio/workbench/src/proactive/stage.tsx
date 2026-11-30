import { useId, useState, type ComponentProps, type ReactNode } from "react";
import FlowStageHeader from "./stage-header.tsx";

/** Each step owns its presentation state without creating navigation history. */
export default function FlowStage({
  className,
  children,
  ...header
}: Omit<
  ComponentProps<typeof FlowStageHeader>,
  "expanded" | "onToggle" | "bodyId"
> & { className: string; children: ReactNode }) {
  const [expanded, setExpanded] = useState(false);
  const bodyId = useId();
  return (
    <section className={`flow-node ${className}`} data-expanded={expanded}>
      <FlowStageHeader
        {...header}
        expanded={expanded}
        bodyId={bodyId}
        onToggle={() => setExpanded((value) => !value)}
      />
      <div
        id={bodyId}
        className="flow-panel-body"
        inert={!expanded}
        aria-hidden={!expanded}
      >
        <div className="flow-panel-content">{children}</div>
      </div>
    </section>
  );
}
