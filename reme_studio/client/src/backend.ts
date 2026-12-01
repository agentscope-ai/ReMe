export interface SpeechValues {
  asr_enabled: boolean;
  tts_enabled: boolean;
  asr_model: string;
  tts_model: string;
  tts_voice: string;
  speech_base_url: string;
}
export interface SpeechCapabilities {
  asr_available: boolean;
  tts_available: boolean;
  dashscope_api_key_set: boolean;
}
export type NavigationGuard = (next: () => void) => void;
export type LaunchInput = {
  cli_args: Record<string, unknown>;
  env: Record<string, string | { keep: true }>;
};
export type EnvField = {
  type: "text" | "url" | "secret";
  source: "override" | "system" | "dotenv" | null;
  is_set: boolean;
  default_set: boolean;
  default_value?: string | null;
  value?: string | null;
};
export type LaunchConfig = {
  answer: LaunchInput;
  metadata: {
    run_id: string;
    listener: { host: string; port: number };
    env_fields: Record<string, EnvField>;
  };
};
export type BackendRequest = {
  type: "backend";
  credentials?: { endpoint: string; token: string };
} & (
  | { action: "get_launch_config" }
  | { action: "health_check"; endpoint: string }
  | { action: "restart_service"; settings: LaunchInput; runId: string }
);

export function cliValue(input: LaunchInput, path: string): unknown {
  let value: unknown = input.cli_args;
  for (const key of path.split(".")) {
    if (!value || typeof value !== "object" || !Object.hasOwn(value, key))
      return undefined;
    value = (value as Record<string, unknown>)[key];
  }
  return value;
}

export function withCliValue(
  input: LaunchInput,
  path: string,
  value?: unknown,
): LaunchInput {
  const keys = path.split(".");
  function update(
    record: Record<string, unknown>,
    depth: number,
  ): Record<string, unknown> {
    const key = keys[depth];
    const previous = Object.hasOwn(record, key) ? record[key] : undefined;
    let replacement = value;
    if (depth < keys.length - 1) {
      const child =
        previous && typeof previous === "object" && !Array.isArray(previous)
          ? (previous as Record<string, unknown>)
          : undefined;
      if (!child && value === undefined) return record;
      const updated = update(child ?? {}, depth + 1);
      if (updated === child) return record;
      replacement = Object.keys(updated).length ? updated : undefined;
    }
    if (replacement === previous) return record;
    if (replacement !== undefined) return { ...record, [key]: replacement };
    const { [key]: _removed, ...rest } = record;
    return rest;
  }
  return { ...input, cli_args: update(input.cli_args, 0) };
}

export function withEnvValue(input: LaunchInput, key: string, value?: string) {
  const env = { ...input.env };
  if (value === undefined) delete env[key];
  else env[key] = value;
  return { ...input, env };
}

export function replacementEndpoint(
  endpoint: string,
  previous: LaunchConfig["metadata"]["listener"],
  next: LaunchConfig["metadata"]["listener"],
): URL {
  const url = new URL(endpoint);
  const port = Number(url.port || (url.protocol === "https:" ? 443 : 80));
  if (previous.port === port && next.port !== previous.port)
    url.port = String(next.port);
  if (
    url.hostname.replace(/^\[|\]$/g, "") === previous.host &&
    !["0.0.0.0", "::"].includes(next.host) &&
    next.host !== previous.host
  )
    url.hostname = next.host.includes(":") ? `[${next.host}]` : next.host;
  return url;
}

/** Only the built-in API-key presets impose form requirements on first-time setup. */
export function setupModelFields(input: LaunchInput): string[] {
  const preset = input.cli_args.config;
  const wrapper = "components.agent_wrapper.default";
  const backend = cliValue(input, wrapper + ".backend");
  if (
    preset === "proactive_cc" &&
    (backend === undefined || backend === "claude_code")
  )
    return ["LLM_API_KEY"];
  if (preset !== "proactive" || (backend !== undefined && backend !== "codex"))
    return [];
  const server =
    "components.codex_app_server." +
    (cliValue(input, wrapper + ".app_server") ?? "default");
  if (
    cliValue(input, server + ".auth_mode") === "oauth" ||
    (cliValue(input, server + ".backend") ?? "sdk") !== "sdk"
  )
    return [];
  return cliValue(input, server + ".base_url")
    ? ["LLM_API_KEY"]
    : ["LLM_API_KEY", "LLM_BASE_URL"];
}

export function validModelEffort(
  input: LaunchInput,
  fields: Record<string, EnvField>,
): boolean {
  const preset = input.cli_args.config;
  if (preset !== "proactive" && preset !== "proactive_cc") return true;
  const backend =
    cliValue(input, "components.agent_wrapper.default.backend") ??
    (preset === "proactive" ? "codex" : "claude_code");
  if (backend !== "codex" && backend !== "claude_code") return true;
  const effort =
    cliValue(input, "components.agent_wrapper.default.effort") ??
    input.env.REME_MODEL_EFFORT ??
    fields.REME_MODEL_EFFORT?.default_value;
  if (!effort) return true;
  return [
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    ...(backend === "codex" ? ["none", "minimal"] : []),
  ].includes(String(effort));
}

/** Studio knows the speech bindings of its bundled presets. A custom binding must be explicit in the CLI. */
export function speechPaths(input: LaunchInput) {
  const builtin =
    input.cli_args.config === "proactive" ||
    input.cli_args.config === "proactive_cc";
  function component(kind: "asr" | "tts") {
    const steps = cliValue(input, `jobs.${kind}.steps`);
    let name: unknown;
    if (Array.isArray(steps)) {
      const step = steps.find((step) => step?.backend === kind + "_step");
      if (!step) return undefined;
      name = step[kind] ?? "default";
    } else if (builtin) name = "default";
    if (typeof name !== "string" || !name || name.includes("."))
      return undefined;
    const path = `components.${kind}.${name}`;
    const backend = cliValue(input, path + ".backend");
    return backend === "dashscope" ||
      (backend === undefined && builtin && name === "default")
      ? path
      : undefined;
  }
  const asr = component("asr"),
    tts = component("tts");
  return {
    asr_enabled: asr ? ["jobs.asr.enabled"] : [],
    tts_enabled: tts ? ["jobs.tts.enabled"] : [],
    asr_model: asr ? [asr + ".model"] : [],
    tts_model: tts ? [tts + ".model"] : [],
    tts_voice: tts
      ? [
          tts + ".voice",
          ...(cliValue(input, tts + ".parameters.voice") !== undefined
            ? [tts + ".parameters.voice"]
            : []),
        ]
      : [],
    speech_base_url: [asr, tts]
      .filter(Boolean)
      .map((path) => path + ".base_url"),
  };
}
