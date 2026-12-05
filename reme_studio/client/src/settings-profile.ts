import { UiError } from "./i18n.ts";
import type { LocationData } from "./location.ts";
import {
  activityLevels,
  dialogueSources,
  sleepDurations,
  type ConnectionSummary,
  type DialogueSource,
  type Settings,
} from "./protocol.ts";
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
  const invalid = () =>
    new UiError("invalidSettingsJson", { file: "settings.json" });
  let doc: unknown;
  try {
    doc = JSON.parse(text);
  } catch {
    throw invalid();
  }
  if (!object(doc)) throw invalid();
  if (!Object.hasOwn(doc, "connections")) {
    if (
      ["activeEndpoint", "endpoint", "connectionMode", ...secrets].some((key) =>
        Object.hasOwn(doc, key),
      )
    )
      throw invalid();
    return doc;
  }
  if (!Array.isArray(doc.connections)) throw invalid();
  // Array order belongs to the file. Field-level edits address records by endpoint.
  const entries = new Map<string, Document>();
  for (const row of doc.connections) {
    if (
      !object(row) ||
      typeof row.endpoint !== "string" ||
      entries.has(row.endpoint)
    )
      throw invalid();
    const { endpoint, ...fields } = row;
    entries.set(endpoint, fields);
  }
  return { ...doc, connections: Object.fromEntries(entries) };
}

function serializeDocument(doc: Document): string {
  const connections = object(doc.connections)
    ? Object.entries(doc.connections).map(([endpoint, fields]) => ({
        endpoint,
        ...(fields as Document),
      }))
    : undefined;
  return JSON.stringify({ ...doc, connections }, null, 2) + "\n";
}

function readLocation(doc: Document): LocationData {
  if (!Object.hasOwn(doc, "location")) return { profiles: {} };
  const location = doc.location;
  if (!object(location) || !object(location.profiles))
    throw new UiError("invalidSettingsJson", { file: "settings.json" });
  return location as LocationData;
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
        (child === undefined && object(original[key])) ||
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
  private observed: string | null = null;
  private reconfigure = false;
  revision = 0;
  private startupEndpoint?: string;
  private writing = Promise.resolve();
  connectionError?: UiError;
  preferenceError?: UiError;
  readonly defaults: Settings;
  settings: Settings;
  connections: Record<string, ConnectionSummary> = {};

  get hasConnectionSelection() {
    return "connections" in this.document || "activeEndpoint" in this.document;
  }

  get localBackend(): unknown {
    return this.builtInLocal ? this.document.localBackend : undefined;
  }

  get localEndpoint(): string {
    const backend = this.localBackend;
    const endpoint = object(backend) ? backend.endpoint : undefined;
    if (typeof endpoint === "string") {
      try {
        const url = new URL(normalizeEndpoint(endpoint));
        if (url.protocol === "http:" && url.pathname === "/") return url.origin;
      } catch {
        // Keep the default local entry available to repair the saved launch.
      }
    }
    return this.defaults.endpoint;
  }

  constructor(
    private readonly backend: SettingsBackend,
    defaults: Settings = defaultSettings,
    private readonly builtInLocal = false,
    private readonly remoteOnly = false,
  ) {
    this.defaults = { ...defaults, connectionMode: null };
    this.settings = { ...this.defaults };
    if (builtInLocal) this.adopt(this.document);
  }

  allowsConnection(mode: ConnectionMode): boolean {
    return mode !== "local" || !this.remoteOnly;
  }

  modeAt(endpoint: string): ConnectionMode {
    return this.builtInLocal && endpoint === this.localEndpoint
      ? "local"
      : connectionMode(endpoint);
  }

  prepareLocalBackendWrite() {
    if (!this.builtInLocal) throw new UiError("invalidAction");
    const base = this.document;
    return (
      value: Document,
      move?: {
        from: string;
        endpoint: string;
        credentials: Partial<Credentials>;
      },
    ) => {
      const edits: Edit[] = [{ path: ["localBackend"], value }];
      if (move) {
        const { from, endpoint, credentials } = move;
        edits.push({
          path: ["connections", endpoint, "mode"],
          value: "local",
        });
        for (const key of secrets)
          edits.push({
            path: ["connections", endpoint, key],
            value: credentials[key],
          });
        if (this.settings.endpoint === from && this.settings.connectionMode)
          edits.push({ path: ["activeEndpoint"], value: endpoint });
      }
      return this.commit(edits, undefined, base);
    };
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
    this.preferenceError = this.reconfigure
      ? new UiError("reconfigureSettings")
      : invalid.length
        ? new UiError("unsupportedPreferences", { fields: invalid.join(", ") })
        : undefined;
    this.connectionError = undefined;
    this.connections = {};
    if (object(doc.connections)) {
      for (const [endpoint, item] of Object.entries(doc.connections)) {
        try {
          if (normalizeEndpoint(endpoint) !== endpoint || !object(item))
            continue;
          const mode = item.mode;
          if (mode !== "selfHosted" && mode !== this.modeAt(endpoint)) continue;
          if (!this.allowsConnection(mode as ConnectionMode)) continue;
          this.connections[endpoint] = {
            mode: mode as ConnectionMode,
            name: typeof item.name === "string" ? item.name : undefined,
            hasApiToken: Boolean(item.apiToken),
            hasPlatformToken: Boolean(item.platformToken),
          };
        } catch {
          // One malformed address must not hide the other saved connections.
        }
      }
    }
    if (this.builtInLocal) {
      const endpoint = this.localEndpoint;
      this.connections[endpoint] ??= {
        mode: "local",
        hasApiToken: false,
        hasPlatformToken: false,
      };
      this.connections[endpoint].builtIn = true;
    }
    const active =
      this.startupEndpoint ??
      doc.activeEndpoint ??
      (this.builtInLocal && !this.reconfigure ? this.localEndpoint : undefined);
    if (active === undefined) return;
    if (this.startupEndpoint && !this.connections[this.startupEndpoint]) {
      this.connections[this.startupEndpoint] = {
        mode: this.modeAt(this.startupEndpoint),
        hasApiToken: false,
        hasPlatformToken: false,
      };
    }
    if (typeof active === "string" && Object.hasOwn(this.connections, active)) {
      this.settings.endpoint = active;
      this.settings.connectionMode = this.connections[active].mode;
    } else {
      this.connectionError = new UiError("invalidEndpoint");
    }
  }

  private observe(text: string | null) {
    if (text !== this.observed) this.revision++;
    this.observed = text;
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
      const text = await this.backend.read();
      const textChanged = text !== this.observed;
      if (this.reconfigure && !textChanged) return false;
      const recovering = this.reconfigure;
      this.observe(text);
      let doc: Document;
      try {
        doc = parse(text);
      } catch (error) {
        if (!(error instanceof UiError) || error.key !== "invalidSettingsJson")
          throw error;
        this.reconfigure = true;
        this.startupEndpoint = undefined;
        this.adopt({ connections: {} });
        return true;
      }
      this.reconfigure = false;
      const changed = recovering || !equal(doc, this.document);
      if (changed) this.adopt(doc);
      return changed || textChanged;
    });
  }

  reset(revision: number) {
    return this.serialize(async () => {
      if (revision !== this.revision) throw new UiError("settingsConflict");
      await this.replaceObserved({ connections: {} });
    });
  }

  getDialogueSources(scope: string): DialogueSource[] {
    const choices = this.document.dialogueSources;
    const selected =
      object(choices) && Object.hasOwn(choices, scope) && choices[scope];
    return Array.isArray(selected)
      ? dialogueSources.filter((source) => selected.includes(source))
      : [];
  }

  setDialogueSource(scope: string, source: DialogueSource, enabled: boolean) {
    const selected = new Set(this.getDialogueSources(scope));
    if (enabled) selected.add(source);
    else selected.delete(source);
    return this.commit([
      { path: ["dialogueSources", scope], value: [...selected].sort() },
    ]);
  }

  async importDialogueSources(choices: Record<string, unknown>) {
    if (this.reconfigure) return;
    if (!Object.hasOwn(this.document, "dialogueSources")) {
      try {
        await this.commit([{ path: ["dialogueSources"], value: choices }]);
      } catch (error) {
        if (!(error instanceof UiError) || error.key !== "settingsConflict")
          throw error;
      }
      await this.load();
    }
    const stored = this.document.dialogueSources;
    if (object(stored)) return stored;
  }

  async readLocation(): Promise<LocationData> {
    return readLocation(parse(await this.backend.read()));
  }

  updateLocation<T>(edit: (location: LocationData) => T): Promise<T> {
    return this.serialize(async () => {
      for (let attempt = 0; attempt < 5; attempt++) {
        const previous = await this.backend.read();
        const doc = parse(previous);
        const location = readLocation(doc);
        const before = JSON.stringify(location);
        const result = edit(location);
        if (JSON.stringify(location) === before) return result;
        const next = serializeDocument({ ...doc, location });
        if (!(await this.backend.replace(previous, next))) continue;
        if (previous === this.observed) {
          this.observe(next);
          this.document = { ...this.document, location };
        }
        return result;
      }
      throw new UiError("settingsConflict");
    });
  }

  private async replaceObserved(doc: Document) {
    const next = serializeDocument(doc);
    if (!(await this.backend.replace(this.observed, next)))
      throw new UiError("settingsConflict");
    this.observe(next);
    this.reconfigure = false;
    this.startupEndpoint = undefined;
    this.adopt(doc);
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

  rename(endpoint: string, name: string) {
    const existing = this.connections[endpoint];
    if (!existing) return Promise.reject(new UiError("invalidEndpoint"));
    return this.commit([
      { path: ["connections", endpoint, "mode"], value: existing.mode },
      {
        path: ["connections", endpoint, "name"],
        value: name.trim() || undefined,
      },
    ]);
  }

  async saveConnection(
    endpoint: string,
    mode: ConnectionMode,
    supplied: Partial<Credentials>,
    activate: boolean,
    name?: string,
  ) {
    if (!this.allowsConnection(mode)) throw new UiError("invalidEndpoint");
    const base = this.document;
    const stored = record(base, endpoint);
    const edits: Edit[] = [
      { path: ["connections", endpoint, "mode"], value: mode },
    ];
    if (activate) edits.push({ path: ["activeEndpoint"], value: endpoint });
    if (name !== undefined)
      edits.push({
        path: ["connections", endpoint, "name"],
        value: name.trim() || undefined,
      });
    for (const key of secrets) {
      const token = supplied[key];
      edits.push({
        path: ["connections", endpoint, key],
        value:
          token === undefined
            ? stored[key]
            : token
              ? await this.backend.seal(endpoint, key, token)
              : undefined,
      });
    }
    await this.commit(edits, "verifiedConnection", base);
  }

  async forget(endpoint: string) {
    if (this.connections[endpoint]?.builtIn) throw new UiError("invalidAction");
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
    await this.commit(edits, "preferences");
  }

  private commit(
    edits: Edit[],
    recovery?: "preferences" | "verifiedConnection",
    base = this.document,
  ) {
    return this.serialize(async () => {
      if (!edits.length) return;
      if (!this.reconfigure) return this.write(base, edits);
      if (!recovery) throw new UiError("reconfigureSettings");
      const own = structuredClone(this.document);
      apply(own, base, edits);
      if (recovery === "verifiedConnection") await this.replaceObserved(own);
      else this.adopt(own);
    });
  }

  private async write(base: Document, edits: Edit[]) {
    for (let attempt = 0; attempt < 5; attempt++) {
      const previous = await this.backend.read();
      if (previous === null && Object.keys(base).length)
        throw new UiError("settingsConflict");
      const doc = parse(previous);
      if (
        edits.some(
          ({ path, value }) =>
            path.length === 2 &&
            path[0] === "connections" &&
            path[1] === doc.activeEndpoint &&
            value === undefined,
        ) &&
        doc.activeEndpoint !== base.activeEndpoint
      )
        throw new UiError("settingsConflict");
      apply(doc, base, edits);
      const next = serializeDocument(doc);
      if (previous === next || (await this.backend.replace(previous, next))) {
        // A later reset may only erase the exact document the user has seen.
        if (previous === this.observed) this.observe(next);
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
