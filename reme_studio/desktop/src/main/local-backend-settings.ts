import type { LaunchInput } from "../../../client/src/backend.ts";
import { UiError } from "../../../client/src/i18n.ts";
import type {
  Credentials,
  SettingsProfile,
} from "../../../client/src/settings-profile.ts";
import type { SettingsFile } from "./settings-file.ts";

const secretFields = new Set(["LLM_API_KEY", "DASHSCOPE_API_KEY"]);
const launchFields = new Set([
  ...secretFields,
  "LLM_BASE_URL",
  "REME_MODEL_NAME",
  "REME_MODEL_EFFORT",
]);

function object(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** Encrypt only explicit local launch overrides in the desktop settings document. */
export class LocalBackendSettings {
  constructor(
    private readonly profile: SettingsProfile,
    private readonly file: Pick<SettingsFile, "seal" | "open">,
  ) {}

  get language() {
    return this.profile.settings.language;
  }

  get workspace(): string | undefined {
    const value = this.profile.localBackend;
    if (
      object(value) &&
      object(value.cli_args) &&
      typeof value.cli_args.workspace_dir === "string"
    )
      return value.cli_args.workspace_dir || undefined;
  }

  private saved(): LaunchInput | undefined {
    const value = this.profile.localBackend;
    if (value === undefined) return;
    if (!object(value) || !object(value.cli_args) || !object(value.env))
      throw new UiError("reconfigureLocalBackend");
    const env: Record<string, string> = {};
    for (const [name, entry] of Object.entries(value.env)) {
      if (!launchFields.has(name) || typeof entry !== "string")
        throw new UiError("reconfigureLocalBackend");
      env[name] = entry;
    }
    return { cli_args: value.cli_args, env };
  }

  async load(): Promise<LaunchInput | undefined> {
    const saved = this.saved();
    if (!saved) return;
    const env = { ...saved.env };
    try {
      for (const name of secretFields) {
        const value = env[name];
        if (typeof value === "string")
          env[name] = await this.file.open("localBackend", name, value);
      }
    } catch {
      throw new UiError("reconfigureLocalBackend");
    }
    return { cli_args: saved.cli_args, env };
  }

  async prepare(input: LaunchInput, from: string) {
    const commit = this.profile.prepareLocalBackendWrite();
    const env: Record<string, string> = {};
    for (const [name, value] of Object.entries(input.env)) {
      if (!launchFields.has(name)) throw new UiError("invalidAction");
      if (!secretFields.has(name)) {
        if (typeof value !== "string") throw new UiError("invalidAction");
        env[name] = value;
      } else if (typeof value === "string") {
        env[name] = await this.file.seal("localBackend", name, value);
      } else {
        const old = this.saved()?.env[name];
        if (!value?.keep || typeof old !== "string")
          throw new UiError("reconfigureLocalBackend");
        env[name] = old;
      }
    }
    return async (endpoint: string) => {
      const value = { endpoint, cli_args: input.cli_args, env };
      if (endpoint === from) return commit(value);
      const current = await this.profile.credentials(from);
      const credentials: Partial<Credentials> = {};
      for (const key of ["apiToken", "platformToken"] as const) {
        if (current[key])
          credentials[key] = await this.file.seal(endpoint, key, current[key]);
      }
      return commit(value, { from, endpoint, credentials });
    };
  }
}
