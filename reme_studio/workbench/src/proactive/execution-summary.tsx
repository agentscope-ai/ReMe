import { Activity, ArrowUpRight } from "lucide-react";
import { translator, type Language } from "../../../client/src/i18n.ts";
import type { OverviewAgent } from "../../../client/src/wire.ts";
import { executionStep } from "./flow.ts";

/** One current task stays visible while the five stage lists are collapsed. */
export default function ExecutionSummary({
  agent,
  status,
  language,
  live,
  onOpen,
}: {
  agent: OverviewAgent;
  status: string;
  language: Language;
  live: boolean;
  onOpen: () => void;
}) {
  const t = translator(language);
  const step = live ? executionStep(agent.active_run?.phase) : null;
  return (
    <button className="flow-execution" type="button" onClick={onOpen}>
      <span className="flow-execution-info">
        <span className="flow-execution-label">
          <Activity size={14} />
          {t("flowCurrentTask")}
        </span>
        <strong>{agent.agent_name}</strong>
        <span className="flow-execution-status">{status}</span>
      </span>
      <span className="flow-execution-steps">
        {(
          ["flowAnalyzeInput", "flowExecuteTask", "flowSubmitRecord"] as const
        ).map((label, index) => (
          <span
            key={label}
            data-current={step === index}
            data-done={step != null && step > index}
          >
            {t(label)}
            <i aria-hidden />
          </span>
        ))}
      </span>
      <ArrowUpRight size={16} className="flow-execution-open" aria-hidden />
    </button>
  );
}
