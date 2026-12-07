import type { ConnectorView } from "./wire.ts";
import { UiError } from "./i18n.ts";
export type { ConnectorView, ConnectorOutputView } from "./wire.ts";

export type ConnectorRequest = { type: "connector" } & (
  | { action: "list" }
  | {
      action: "create";
      name: string;
      runtime_names: string[];
      binding: { url: string };
    }
  | {
      action: "update";
      source_id: string;
      name?: string;
      enabled?: boolean;
      outputs?: Record<string, string[]>;
    }
);

/** A narrow host request; icons and presentation preferences never enter the payload. */
export function connectorPayload(request: ConnectorRequest): object {
  const { action } = request;
  const fields = [
    "type",
    "action",
    ...(action === "list"
      ? []
      : action === "create"
        ? ["name", "runtime_names", "binding"]
        : ["source_id", "name", "enabled", "outputs"]),
  ];
  if (
    !["list", "create", "update"].includes(action) ||
    Object.keys(request).some((key) => !fields.includes(key))
  )
    throw new Error("Invalid source operation");
  if (action === "list") return { action };
  const result: Record<string, unknown> = { action };
  if (action === "create") {
    const url = new URL(request.binding.url);
    if (!["http:", "https:"].includes(url.protocol))
      throw new Error("Invalid source URL");
    result.binding = { url: url.href };
  } else {
    if (
      !/^(?:source_[0-9a-f]{32}|preset:[\p{L}\p{N}_-]{1,80})$/u.test(
        request.source_id,
      )
    )
      throw new Error("Invalid source identity");
    result.source_id = request.source_id;
    if (request.enabled !== undefined) {
      if (typeof request.enabled !== "boolean")
        throw new Error("Invalid source enabled flag");
      result.enabled = request.enabled;
    }
  }
  if ("name" in request && request.name !== undefined) {
    if (
      typeof request.name !== "string" ||
      !request.name.trim() ||
      request.name.length > 80
    )
      throw new Error("Invalid source name");
    result.name = request.name.trim();
  }
  const validateTargets = (names: string[], allowEmpty: boolean) => {
    if (
      !Array.isArray(names) ||
      (!allowEmpty && !names.length) ||
      names.some(
        (name) =>
          typeof name !== "string" || !/^[\p{L}\p{N}_-]{1,80}$/u.test(name),
      ) ||
      new Set(names.map((name) => name.toLowerCase())).size !== names.length
    )
      throw new Error("Invalid source targets");
    return names;
  };
  if (action === "create") {
    result.runtime_names = validateTargets(request.runtime_names, false);
  } else if (request.outputs !== undefined) {
    if (
      !request.outputs ||
      typeof request.outputs !== "object" ||
      Array.isArray(request.outputs) ||
      !Object.keys(request.outputs).length
    )
      throw new Error("Invalid source outputs");
    for (const [source, names] of Object.entries(request.outputs)) {
      if (!/^[\p{L}\p{N}_-]{1,80}$/u.test(source))
        throw new Error("Invalid output source");
      validateTargets(names, true);
    }
    result.outputs = request.outputs;
  }
  if (action === "create" && (!result.name || !result.runtime_names))
    throw new Error("Incomplete source definition");
  if (action === "update" && Object.keys(result).length === 2)
    throw new Error("Empty source update");
  return result;
}

export type ConnectorList = { items: ConnectorView[]; total: number };

/** Merge a project into both existing local dialogue outputs without changing collection gates. */
export function projectInputUpdates(
  sources: ConnectorView[],
  agentName: string,
): ConnectorRequest[] {
  const required = new Set(["codex_dialogue", "claude_code_dialogue"]);
  const updates: ConnectorRequest[] = [];
  for (const source of sources) {
    const outputs: Record<string, string[]> = {};
    for (const output of source.outputs) {
      if (
        !["codex_dialogue", "claude_code_dialogue"].includes(output.source) ||
        output.remote_client != null
      )
        continue;
      required.delete(output.source);
      if (!output.runtime_names.includes(agentName))
        outputs[output.source] = [...output.runtime_names, agentName];
    }
    if (Object.keys(outputs).length)
      updates.push({
        type: "connector",
        action: "update",
        source_id: source.source_id,
        outputs,
      });
  }
  if (required.size) throw new UiError("projectInputsUnavailable");
  return updates;
}
