import { UiError } from "./i18n.ts";
import { activityLevels, sleepDurations, type Settings } from "./protocol.ts";
import {
  connectionMode,
  defaultSettings,
  normalizeEndpoint,
  type ConnectionMode,
} from "./settings.ts";

type Document = Record<string, unknown>;
export type Credentials = { apiToken: string; platformToken: string };
type Secret = keyof Credentials;
const secrets = ["apiToken", "platformToken"] as const;

export interface SettingsBackend {
  read(): Promise<string | null>;
  replace(previous: string | null, next: string): Promise<boolean>;
  seal(endpoint: string, field: Secret, value: string): Promise<string>;
  open(endpoint: string, field: Secret, value: string): Promise<string>;
}

function object(value: unknown): value is Document {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function parse(text: string | null): Document {
  if (text === null) return {};
  try {
    const value: unknown = JSON.parse(text);
    if (object(value)) {
      // Older desktop and browser profiles stored the active connection next to preferences.
      if (
        typeof value.endpoint === "string" &&
        !("activeEndpoint" in value) &&
        !("connections" in value)
      ) {
        const { endpoint, connectionMode: mode, ...preferences } = value;
        if (mode === null || !endpoint) return preferences;
        preferences.activeEndpoint = endpoint;
        if (mode !== undefined) {
          try {
            preferences.connections = {
              [normalizeEndpoint(endpoint)]: { mode },
            };
          } catch {
            // adopt() reports the invalid address without hiding usable preferences.
          }
        }
        return preferences;
      }
      return value;
    }
  } catch {
    /* Report the same error for malformed JSON and an invalid root. */
  }
  throw new UiError("invalidSettingsJson", { file: "settings.json" });
}

function record(doc: Document, endpoint: string): Document {
  const item = object(doc.connections) && doc.connections[endpoint];
  return object(item) ? item : {};
}

function view(doc: Document, defaults: Settings): Settings {
  const settings = { ...defaults };
  for (const key of Object.keys(defaultSettings) as (keyof Settings)[]) {
    if (key === "endpoint") continue;
    const value = doc[key];
    if (typeof value !== typeof defaultSettings[key]) continue;
    if (key === "theme" && !["system", "light", "dark"].includes(String(value)))
      continue;
    if (key === "language" && value !== "en" && value !== "zh") continue;
    if (
      key === "activityLevel" &&
      !activityLevels.some((level) => level === value)
    )
      continue;
    if (key === "sleepMinutes" && !sleepDurations.includes(Number(value)))
      continue;
    if (
      typeof value === "number" &&
      (!Number.isFinite(value) ||
        (key === "scale" && (value < 0.7 || value > 1.5)) ||
        (key === "quietUntil" && value < 0) ||
        (key === "voiceVolume" && (value < 0 || value > 1)))
    )
      continue;
    Object.assign(settings, { [key]: value });
  }
  const { anchor, windowBounds } = doc;
  if (object(anchor) && Number.isFinite(anchor.x) && Number.isFinite(anchor.y))
    settings.anchor = { x: Number(anchor.x), y: Number(anchor.y) };
  if (
    object(windowBounds) &&
    ["x", "y", "width", "height"].every((k) =>
      Number.isFinite(windowBounds[k]),
    ) &&
    Number(windowBounds.width) >= 500 &&
    Number(windowBounds.height) >= 400
  )
    settings.windowBounds = {
      x: Number(windowBounds.x),
      y: Number(windowBounds.y),
      width: Number(windowBounds.width),
      height: Number(windowBounds.height),
    };
  return settings;
}

type Edit = { path: string[]; value?: unknown };
function equal(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

// Compare individual leaves so two writers can independently edit one connection.
function apply(doc: Document, base: Document, edits: Edit[]) {
  for (const { path, value } of edits) {
    let target = doc;
    let original = base;
    for (const key of path.slice(0, -1)) {
      const child = target[key];
      if (
        (child === undefined && object(original[key]) && value !== undefined) ||
        (child !== undefined && !object(child))
      )
        throw new UiError("settingsConflict");
      target = object(child) ? child : (target[key] = {});
      original = object(original[key]) ? original[key] : {};
    }
    const key = path.at(-1)!;
    if (equal(target[key], value)) continue;
    if (!equal(target[key], original[key]))
      throw new UiError("settingsConflict");
    if (value === undefined) delete target[key];
    else target[key] = value;
  }
}

export class SettingsProfile {
  private document: Document = {};
  private startupEndpoint?: string;
  private writing = Promise.resolve();
  connectionError?: UiError;
  preferenceError?: UiError;
  readonly defaults: Settings;
  settings: Settings;

  constructor(
    private readonly backend: SettingsBackend,
    defaults: Settings = defaultSettings,
  ) {
    this.defaults = { ...defaults, connectionMode: null };
    this.settings = { ...this.defaults };
  }

  useStartupEndpoint(value: string) {
    this.startupEndpoint = normalizeEndpoint(value);
    this.adopt(this.document);
  }

  private adopt(doc: Document) {
    if (doc.activeEndpoint !== this.document.activeEndpoint)
      this.startupEndpoint = undefined;
    this.document = doc;
    this.settings = view(doc, this.defaults);
    const invalid = Object.keys(defaultSettings).filter(
      (key) =>
        key !== "endpoint" &&
        Object.hasOwn(doc, key) &&
        doc[key] !== this.settings[key as keyof Settings],
    );
    this.preferenceError = invalid.length
      ? new UiError("unsupportedPreferences", { fields: invalid.join(", ") })
      : undefined;
    this.connectionError = undefined;
    if (this.startupEndpoint) {
      this.settings.endpoint = this.startupEndpoint;
      this.settings.connectionMode = connectionMode(this.startupEndpoint);
      return;
    }
    if (doc.activeEndpoint === undefined) return;
    try {
      if (typeof doc.activeEndpoint !== "string")
        throw new UiError("invalidEndpoint");
      const endpoint = normalizeEndpoint(doc.activeEndpoint);
      const mode = record(doc, endpoint).mode ?? connectionMode(endpoint);
      if (mode !== "selfHosted" && mode !== connectionMode(endpoint))
        throw new UiError("invalidEndpoint");
      this.settings.endpoint = endpoint;
      this.settings.connectionMode = mode as ConnectionMode;
    } catch {
      this.connectionError = new UiError("invalidEndpoint");
    }
  }

  private serialize<T>(operation: () => Promise<T>) {
    const result = this.writing.then(operation);
    this.writing = result.then(
      () => {},
      () => {},
    );
    return result;
  }

  load() {
    return this.serialize(async () => {
      const doc = parse(await this.backend.read());
      const changed = !equal(doc, this.document);
      if (changed) this.adopt(doc);
      return changed;
    });
  }

  async credentials(
    endpoint: string,
    supplied: Partial<Credentials> = {},
  ): Promise<Credentials> {
    const item = record(this.document, endpoint);
    const read = async (key: Secret) => {
      if (supplied[key] !== undefined) return supplied[key]!;
      const value = item[key];
      if (value === undefined) return "";
      try {
        if (typeof value === "string" && value)
          return await this.backend.open(endpoint, key, value);
      } catch {
        /* Allow replacing an inaccessible credential through the connection form. */
      }
      throw new UiError("unreadableCredential", { field: key });
    };
    return {
      apiToken: await read("apiToken"),
      platformToken: await read("platformToken"),
    };
  }

  async remember(
    endpoint: string,
    mode: ConnectionMode,
    supplied: Partial<Credentials>,
  ) {
    const edits: Edit[] = [
      { path: ["activeEndpoint"], value: endpoint },
      { path: ["connections", endpoint, "mode"], value: mode },
    ];
    for (const key of secrets) {
      const token = supplied[key];
      const stored = record(this.document, endpoint)[key];
      edits.push({
        path: ["connections", endpoint, key],
        value:
          token === undefined
            ? stored
            : token
              ? await this.backend.seal(endpoint, key, token)
              : undefined,
      });
    }
    await this.commit(edits);
  }

  async forget(endpoint: string) {
    const edits: Edit[] = [{ path: ["connections", endpoint] }];
    if (
      this.document.activeEndpoint === endpoint ||
      this.startupEndpoint === endpoint
    )
      edits.push({ path: ["activeEndpoint"] });
    await this.commit(edits);
  }

  async preferences(update: Partial<Settings>) {
    const edits: Edit[] = [];
    for (const [key, value] of Object.entries(update)) {
      if (key === "anchor" || key === "windowBounds") {
        const fields =
          key === "anchor" ? ["x", "y"] : ["x", "y", "width", "height"];
        if (object(value)) {
          for (const [field, coordinate] of Object.entries(value)) {
            if (fields.includes(field) && Number.isFinite(coordinate))
              edits.push({ path: [key, field], value: coordinate });
          }
        }
      } else if (Object.hasOwn(defaultSettings, key) && key !== "endpoint")
        edits.push({ path: [key], value });
    }
    await this.commit(edits);
  }

  private commit(edits: Edit[]) {
    const base = this.document;
    return this.serialize(() => this.write(base, edits));
  }

  private async write(base: Document, edits: Edit[]) {
    if (!edits.length) return;
    for (let attempt = 0; attempt < 5; attempt++) {
      const previous = await this.backend.read();
      if (previous === null && Object.keys(base).length)
        throw new UiError("settingsConflict");
      const doc = parse(previous);
      apply(doc, base, edits);
      const next = JSON.stringify(doc, null, 2) + "\n";
      if (previous === next || (await this.backend.replace(previous, next))) {
        // Only adopt our own edits here. External connection changes must pass the controller's validation.
        const own = structuredClone(this.document);
        apply(own, base, edits);
        if (edits.some((edit) => edit.path[0] === "activeEndpoint"))
          this.startupEndpoint = undefined;
        this.adopt(own);
        return;
      }
    }
    throw new UiError("settingsConflict");
  }
}
