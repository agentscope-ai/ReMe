import type {
  ConnectorView,
  ConnectorOutputView,
} from "../../../client/src/wire.ts";
import type { translator } from "../../../client/src/i18n.ts";

/** Remote recipients belong to the receiving service, not this topology. */
export function localRecipients(source: ConnectorView): string[] {
  return [
    ...new Set(
      source.outputs
        .filter((output) => output.remote_client === null)
        .flatMap((output) => output.runtime_names),
    ),
  ];
}

export function outputLabel(
  output: ConnectorOutputView,
  t: ReturnType<typeof translator>,
): string {
  switch (output.kind) {
    case "trace":
      return t("flowTraceOutput");
    case "dialogue":
      return t("flowDialogueOutput");
    case "event":
      return t("flowEventOutput");
    case "time":
      return t("flowTimeType");
    default:
      return t("flowResourceOutput");
  }
}

export function outputTargets(
  source?: ConnectorView,
): Record<string, string[]> {
  return source
    ? Object.fromEntries(
        source.outputs.map((output) => [
          output.source,
          [...output.runtime_names],
        ]),
      )
    : { cloudevents: [] };
}

/** Send only changed outputs so editing Markdown cannot overwrite Trace routing. */
export function outputPatch(
  targets: Record<string, string[]>,
  baseline: Record<string, string[]>,
): Record<string, string[]> {
  return Object.fromEntries(
    Object.entries(targets).filter(
      ([source, names]) =>
        JSON.stringify(names) !== JSON.stringify(baseline[source]),
    ),
  );
}
