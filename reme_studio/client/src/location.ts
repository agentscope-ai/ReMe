import { randomUUID } from "./uuid.ts";
import { UiError } from "./i18n.ts";
import { JobError, type ReMeClient } from "./reme-client.ts";
import type { SettingsProfile } from "./settings-profile.ts";

export type LocationMode = "off" | "query" | "interval";
type LocationPlatform = "windows" | "macos" | "web" | "android" | "ios";
type Trigger = "query" | "interval";
type Status = "idle" | "permission" | "unavailable" | "retrying";

export type LocationFix = {
  latitude: number;
  longitude: number;
  accuracy_m: number | null;
  captured_at: string;
};

type Record = LocationFix & {
  id: string;
  device_id: string;
  platform: LocationPlatform;
  trigger: Trigger;
  timezone: string | null;
};

export type LocationSource = {
  platform: LocationPlatform;
  sample(signal: AbortSignal, prompt: boolean): Promise<LocationFix>;
};

export type LocationSettings = { mode: LocationMode; intervalMinutes: number };
export type LocationState = LocationSettings & {
  scope: string;
  status: Status;
  queued: number;
  discarded: number;
  lastSent: string | null;
};

const defaults: LocationSettings = { mode: "off", intervalMinutes: 60 };
const maxQueue = 100;

type Profile = LocationSettings & {
  queue: Record[];
  discarded: number;
  nextSample: number;
  lastSent: string | null;
};
export type LocationData = {
  deviceId?: string;
  profiles: { [scope: string]: Profile };
};
type Target = {
  scope: string;
  client: ReMeClient;
  workspace: string;
  abort: AbortController;
};

const emptyProfile = (): Profile => ({
  ...defaults,
  queue: [],
  discarded: 0,
  nextSample: 0,
  lastSent: null,
});

export class LocationPermissionError extends Error {}

export function validFix(fix: LocationFix): boolean {
  return (
    Number.isFinite(fix.latitude) &&
    Math.abs(fix.latitude) <= 90 &&
    Number.isFinite(fix.longitude) &&
    Math.abs(fix.longitude) <= 180 &&
    (fix.accuracy_m === null ||
      (Number.isFinite(fix.accuracy_m) && fix.accuracy_m >= 0)) &&
    Number.isFinite(Date.parse(fix.captured_at))
  );
}

export function browserLocation(): LocationSource | undefined {
  if (!globalThis.isSecureContext || !globalThis.navigator?.geolocation)
    return undefined;
  return {
    platform: "web",
    async sample(signal, prompt) {
      if (!prompt) {
        const permission = await navigator.permissions
          ?.query({ name: "geolocation" })
          .catch(() => null);
        if (permission?.state !== "granted")
          throw new LocationPermissionError();
      }
      signal.throwIfAborted();
      const position = await new Promise<GeolocationPosition>(
        (resolve, reject) => {
          const abort = () => reject(signal.reason);
          signal.addEventListener("abort", abort, { once: true });
          navigator.geolocation.getCurrentPosition(
            (fix) => {
              signal.removeEventListener("abort", abort);
              resolve(fix);
            },
            (error) => {
              signal.removeEventListener("abort", abort);
              reject(error.code === 1 ? new LocationPermissionError() : error);
            },
            { maximumAge: 0, timeout: 12_000 },
          );
        },
      );
      signal.throwIfAborted();
      return {
        latitude: position.coords.latitude,
        longitude: position.coords.longitude,
        accuracy_m: position.coords.accuracy,
        captured_at: new Date(position.timestamp).toISOString(),
      };
    },
  };
}

/** One verified connection owns each sampling decision and queued upload. */
export class LocationReporter {
  private target?: Target;
  private tick?: ReturnType<typeof setInterval>;
  private active = true;
  private working?: Promise<void>;
  private status: Status = "idle";
  private lastState?: LocationState;
  private pendingQuery = false;

  constructor(
    private readonly source: LocationSource,
    private readonly settings: SettingsProfile,
    private readonly publish: (state?: LocationState) => void,
  ) {}

  private async show(target: Target) {
    if (this.target !== target) return;
    const { queue, mode, intervalMinutes, discarded, lastSent } =
      (await this.settings.readLocation()).profiles[target.scope] ??
      emptyProfile();
    if (this.target !== target) return;
    const state = {
      scope: target.scope,
      mode,
      intervalMinutes,
      discarded,
      lastSent,
      queued: queue.length,
      status: this.status,
    };
    if (JSON.stringify(state) === JSON.stringify(this.lastState)) return;
    this.lastState = state;
    this.publish(state);
  }

  connect(scope: string, client: ReMeClient, workspace: string) {
    if (scope === this.target?.scope) return;
    this.disconnect();
    this.target = { scope, client, workspace, abort: new AbortController() };
    this.run();
    this.tick = setInterval(() => this.run(), 30_000);
  }

  disconnect() {
    this.target?.abort.abort();
    this.target = undefined;
    clearInterval(this.tick);
    this.tick = undefined;
    this.status = "idle";
    this.lastState = undefined;
    this.pendingQuery = false;
    this.publish();
  }

  async close() {
    this.disconnect();
    await this.working;
  }

  visible(active: boolean) {
    this.active = active;
    if (active) this.run();
    else if (this.target) {
      this.target.abort.abort();
      this.target.abort = new AbortController();
    }
  }

  query() {
    this.run("query");
  }

  async configure(scope: string, settings: LocationSettings) {
    const target = this.target;
    if (!target || target.scope !== scope)
      throw new Error("Location destination changed");
    if (
      !["off", "query", "interval"].includes(settings.mode) ||
      !Number.isInteger(settings.intervalMinutes) ||
      settings.intervalMinutes < 1 ||
      settings.intervalMinutes > 1440
    )
      throw new Error("Invalid location reporting settings");
    // Start the interactive permission request before waiting on browser storage.
    const signal = target.abort.signal;
    const first =
      settings.mode !== "off" &&
      (this.status === "permission" ||
        !this.lastState ||
        this.lastState.mode === "off");
    const permission = first
      ? this.source.sample(signal, true).then(
          (fix) => ({ fix, status: "idle" as const }),
          (error) => ({
            fix: null,
            status:
              error instanceof LocationPermissionError
                ? ("permission" as const)
                : ("unavailable" as const),
          }),
        )
      : undefined;
    if (settings.mode === "off") {
      target.abort.abort();
      target.abort = new AbortController();
    }
    await this.settings.updateLocation((data) => {
      if (this.target !== target) return;
      const profile = data.profiles[scope] ?? emptyProfile();
      if (
        profile.intervalMinutes !== settings.intervalMinutes ||
        profile.mode !== settings.mode
      )
        profile.nextSample = 0;
      if (settings.mode === "off") profile.queue = [];
      data.profiles[scope] = {
        ...profile,
        mode: settings.mode,
        intervalMinutes: settings.intervalMinutes,
      };
    });
    if (this.target !== target) return;
    this.status = "idle";
    if (permission) {
      const pending = (async () => {
        const result = await permission;
        if (signal.aborted || this.target !== target) return;
        this.status = result.status;
        if (result.fix && settings.mode === "interval") {
          await this.save(target, result.fix, "interval", signal);
          await this.flush(target, signal);
        }
      })();
      this.track(target, pending);
    }
    await this.show(target);
    if (!permission) this.run();
  }

  private run(trigger: Trigger = "interval") {
    const target = this.target;
    if (!target || !this.active) return;
    const signal = target.abort.signal;
    if (this.working) {
      if (trigger === "query") this.pendingQuery = true;
      return;
    }
    this.track(target, this.work(target, signal, trigger));
  }

  private track(target: Target, task: Promise<void>) {
    const signal = target.abort.signal;
    const work = task
      .catch(() => {
        if (this.target === target && !signal.aborted) this.status = "retrying";
      })
      .then(() => this.show(target))
      .catch(() => {});
    this.working = work;
    void work.then(() => {
      if (this.working !== work) return;
      this.working = undefined;
      const trigger = this.pendingQuery ? "query" : "interval";
      this.pendingQuery = false;
      if (trigger === "query" || (this.target && this.target !== target))
        this.run(trigger);
    });
  }

  private async work(target: Target, signal: AbortSignal, trigger: Trigger) {
    const { scope } = target;
    const profile = (await this.settings.readLocation()).profiles[scope];
    if (!profile || profile.mode === "off" || signal.aborted) return;
    if (signal.aborted) return;
    if (this.status === "permission") {
      await this.flush(target, signal);
      return;
    }
    const now = Date.now();
    if (
      (profile.mode === "query" && trigger !== "query") ||
      profile.nextSample > now
    ) {
      await this.flush(target, signal);
      return;
    }
    // Compare-and-swap the due time before invoking the provider across tabs.
    const claimed = await this.settings.updateLocation((data) => {
      const current = data.profiles[scope];
      if (
        signal.aborted ||
        current?.mode !== profile.mode ||
        current.nextSample > now
      )
        return null;
      current.nextSample = now + 15_000;
      return current.nextSample;
    });
    if (claimed === null) {
      await this.flush(target, signal);
      return;
    }
    try {
      const fix = await this.source.sample(signal, false);
      signal.throwIfAborted();
      await this.save(target, fix, trigger, signal);
      this.status = "idle";
    } catch (error) {
      if (!signal.aborted)
        this.status =
          error instanceof LocationPermissionError
            ? "permission"
            : "unavailable";
      await this.settings.updateLocation((data) => {
        const current = data.profiles[scope];
        if (current?.nextSample === claimed)
          current.nextSample = signal.aborted ? 0 : Date.now() + 60_000;
      });
    }
    if (!signal.aborted) await this.flush(target, signal);
  }

  private async save(
    target: Target,
    fix: LocationFix,
    trigger: Trigger,
    signal: AbortSignal,
  ) {
    if (!validFix(fix) || Date.now() - Date.parse(fix.captured_at) > 120_000)
      throw new Error("Invalid or stale location fix");
    const id = randomUUID();
    await this.settings.updateLocation((data) => {
      const profile = data.profiles[target.scope];
      if (!profile || profile.mode === "off" || signal.aborted) return;
      profile.queue.push({
        ...fix,
        id,
        device_id: (data.deviceId ??= randomUUID()),
        platform: this.source.platform,
        trigger,
        timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || null,
      });
      if (profile.mode === "interval")
        profile.nextSample = Date.now() + profile.intervalMinutes * 60_000;
      if (profile.queue.length > maxQueue) {
        profile.queue.shift();
        profile.discarded++;
      }
    });
  }

  private async flush(target: Target, signal: AbortSignal) {
    for (;;) {
      signal.throwIfAborted();
      const profile = (await this.settings.readLocation()).profiles[
        target.scope
      ];
      if (!profile || profile.mode === "off" || !profile.queue.length) return;
      const pending = profile.queue[0]!;
      try {
        await target.client.call(
          "location_append",
          { ...pending, expected_workspace: target.workspace },
          signal,
          { timeoutMs: 12_000 },
        );
      } catch (error) {
        const rejected =
          error instanceof JobError &&
          ["location_invalid", "location_conflict"].includes(error.code);
        const legacyRejection =
          error instanceof UiError &&
          error.key === "httpError" &&
          [409, 413, 422].includes(Number(error.values.status));
        if (!rejected && !legacyRejection) throw error;
        await this.settings.updateLocation((data) => {
          const current = data.profiles[target.scope];
          if (
            !current ||
            !current.queue.some((record) => record.id === pending.id)
          )
            return;
          current.queue = current.queue.filter(
            (record) => record.id !== pending.id,
          );
          current.discarded++;
        });
        continue;
      }
      await this.settings.updateLocation((data) => {
        const current = data.profiles[target.scope];
        if (!current || current.mode === "off") return;
        current.queue = current.queue.filter(
          (record) => record.id !== pending.id,
        );
        current.lastSent = new Date().toISOString();
      });
      if (this.status === "retrying") this.status = "idle";
    }
  }
}
