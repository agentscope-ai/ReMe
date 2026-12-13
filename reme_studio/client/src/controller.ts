import { randomUUID } from "./uuid.ts";
import { errorText, languages, translate, UiError } from "./i18n.ts";
import type { Credentials } from "./settings-profile.ts";
import { LocationReporter, type LocationSource } from "./location.ts";
import { BubbleQueue } from "./bubbles.ts";
import type { Reminder } from "./bubbles.ts";
import { PresentationController } from "./presentation.ts";
import {
  activityNotice,
  displayMessages,
  readRemyReminder,
} from "./messages.ts";
import { surfaceKey, replyText } from "./surface.ts";
import { NotificationPolicy } from "./notifications.ts";
import { emptySpeech, SpeechController } from "./speech-controller.ts";
import type { SystemNotice, SystemNotificationHost } from "./notifications.ts";
import { delay, ReMeClient, requiredCredential } from "./reme-client.ts";
import { SessionModel } from "./session-model.ts";
import { watchProactiveOverview } from "./proactive-overview.ts";
import {
  cloudProvider,
  connectionMode,
  normalizeEndpoint,
  type ClientStorage,
} from "./settings.ts";
import { requestWorkspace } from "./workspace.ts";
import { resolveWorkspaceFile } from "./links.ts";
import { emptyReply, failureOutcome, reduceReply } from "./transcript.ts";
import type { ReplyProgress } from "./transcript.ts";
import type {
  StudioState,
  PendingTurn,
  ClientInfo,
  ConnectionUpdate,
  Settings,
  Presentation,
  Receipt,
  AgentMessage,
  AgentView,
  StreamChunk,
  Activities,
  Behavior,
  PlaybackStatus,
  SettingsUpdate,
  StudioCommand,
  StudioPage,
  WorkspaceRequest,
  ItemTarget,
  TaskReminder,
} from "./protocol.ts";
import { activityLevels, sleepDurations } from "./protocol.ts";

export function validateItemTarget(
  value: unknown,
): asserts value is ItemTarget {
  const target = value as ItemTarget | null;
  if (
    !target ||
    !["message", "mail"].includes(target.kind) ||
    typeof target.id !== "string" ||
    !target.id ||
    target.id.length > 8192 ||
    target.id.includes("\0") ||
    (target.kind === "mail" &&
      (typeof target.agentName !== "string" ||
        !target.agentName ||
        target.agentName.length > 128))
  )
    throw new UiError("invalidAction");
}

export interface CompanionBehavior {
  value: Behavior;
  dragging: boolean;
  readonly foregroundActive: boolean;
  reset(): void;
  observe(activities: Activities, live: boolean, now: number): void;
  touch(): void;
  play(clip: string): void;
  report(id: number, status: PlaybackStatus): void;
  resolve(
    state: StudioState & { reminderId: string | null },
    visible: boolean,
  ): Behavior;
}

function checkReply(reply: ReplyProgress) {
  if (reply.error) throw new Error(reply.error);
  if (reply.outcome === "interrupted") throw new UiError("interrupted");
  if (reply.outcome !== "completed" && reply.outcome !== "waiting")
    throw new UiError("replyIncomplete");
}

async function readClientInfo(
  client: ReMeClient,
  signal: AbortSignal,
): Promise<ClientInfo> {
  const fields = [
    "workspace_dir",
    "timezone",
    "resource_dir",
    "daily_dir",
    "digest_dir",
    "tag_key",
    "jobs",
    "location",
    "speech_revision",
  ] as const;
  const info = await client.call<Pick<ClientInfo, (typeof fields)[number]>>(
    "service_info",
    { fields },
    signal,
  );
  signal.throwIfAborted();
  if (!Array.isArray(info?.jobs) || typeof info.workspace_dir !== "string")
    throw new UiError("invalidReMeService");
  return {
    ...info,
    asr: info.jobs.includes("asr"),
    tts: info.jobs.includes("tts"),
    speech_revision: info.speech_revision ?? "",
    accept_resource_uploads: false,
    resource_upload_handoffs: false,
  };
}

export function initialStudioState(
  settings: StudioState["settings"],
  behavior?: Behavior,
): StudioState {
  return {
    revision: 0,
    connection: "connecting",
    chatConnection: "connecting",
    chatError: "",
    connectionError: "",
    connections: {},
    settingsRevision: 0,
    settings,
    clientInfo: null,
    selectedAgentName: "Remy",
    agents: [],
    sessionId: null,
    status: null,
    messages: [],
    reminders: [],
    pending: null,
    surface: null,
    unread: 0,
    readMessageIds: [],
    activePage: "remy",
    documentTarget: null,
    chatVisible: false,
    chatFocused: false,
    systemNotificationStatus: "unavailable",
    focusTarget: null,
    focusRequest: 0,
    behavior: behavior ?? {
      animation: { id: 0, clip: "idle", mode: "hold" },
      label: "",
    },
    speech: emptySpeech(),
  };
}

export class ClientController {
  readonly model = new SessionModel();
  readonly bubbles: BubbleQueue;
  // Paint acknowledgements must stay distinct when the same item moves between queues.
  private bubbleSequence = 0;
  private readonly nextPresentationId = () => ++this.bubbleSequence;
  private readonly instantBubbles = new BubbleQueue(
    0,
    () => {},
    Infinity,
    false,
    this.nextPresentationId,
  );
  private readonly replayBubbles = new BubbleQueue(
    0,
    () => {},
    Infinity,
    true,
    this.nextPresentationId,
  );
  private replay: { target: ItemTarget; message: AgentMessage } | null = null;
  private replayRequest = 0;
  private menuOpen = false;
  private agentListVersion = 0;
  private menuSequence = 0;
  readonly state: StudioState;
  readonly speech: SpeechController;
  readonly location?: LocationReporter;
  private readonly presentationController = new PresentationController();
  private messageInputs: unknown[] = [];
  private visibleReminder: Reminder | null = null;
  private scope = "";
  private lifecycle: AbortController | null = null;
  private subscriptionAttempt?: AbortController;
  private stream: AbortController | null = null;
  private running: Promise<void> = Promise.resolve();
  private clock: ReturnType<typeof setInterval> | undefined;
  private remyConnection: StudioState["chatConnection"] = "connecting";
  private sessionIssue: unknown = null;
  private get ready() {
    return this.remyConnection === "connected";
  }
  private companionVisible: boolean;
  private companionReady = false;
  private remyConversationVisible = true;
  private readonly notificationPolicy = new NotificationPolicy();
  private readonly notified = new Set<string>();
  private readonly systemReminders = new Map<string, "pending" | "failed">();
  private pendingNotice: SystemNotice | null = null;
  private generation = 0;
  private tryingDefault = false;
  private documentRequest = 0;
  private openedFile?: {
    path: string;
    type: "load" | "image";
    response: Awaited<ReturnType<typeof requestWorkspace>>;
  };
  private credentials: Credentials = { apiToken: "", platformToken: "" };
  private settingsWrites: Promise<void> = Promise.resolve();
  private closed = false;
  private flushedAt = 0;
  private connectionIssue: unknown = null;
  private pendingIssue: unknown = null;
  private chatPending: PendingTurn | null = null;
  private childWatch: AbortController | null = null;
  private overviewWatch: AbortController | null = null;
  private overviewWatching: Promise<void> = Promise.resolve();
  private overviewSequence = 0;
  private childWatching: Promise<void> = Promise.resolve();
  private children = new Map<
    string,
    {
      model: SessionModel;
      pending: PendingTurn | null;
      reply: ReplyProgress;
      error: unknown;
      connected: boolean;
      stream?: AbortController;
      sending?: Promise<void>;
    }
  >();

  constructor(
    readonly storage: ClientStorage,
    private readonly publish: (state: StudioState) => void,
    private readonly behavior?: CompanionBehavior,
    private readonly notifications?: SystemNotificationHost,
    command: (command: StudioCommand) => void = () => {},
    private readonly fetchRequest: typeof fetch = (...args) =>
      globalThis.fetch(...args),
    locationSource?: LocationSource,
  ) {
    this.companionVisible = Boolean(behavior);
    this.state = initialStudioState(storage.settings, behavior?.value);
    if (locationSource)
      this.location = new LocationReporter(
        locationSource,
        storage.profile,
        (state) => {
          this.state.location = state;
          this.emit();
        },
      );
    this.state.systemNotificationStatus =
      notifications?.status() ?? "unavailable";
    this.bubbles = new BubbleQueue(
      10 * 60_000,
      (id) => {
        const receipt = this.presentation()?.receipts[id];
        if (receipt) {
          receipt.suppressed = true;
          this.storage.changed();
        }
      },
      3,
      true,
      this.nextPresentationId,
    );
    this.speech = new SpeechController(
      () => ({
        sessionId: this.state.sessionId,
        connected: this.ready && !this.closed,
        chatVisible: this.state.chatVisible,
        visible: this.state.chatVisible || this.companionVisible,
        settings: this.state.settings,
      }),
      () => this.client(),
      (speech) => {
        this.state.speech = speech;
        this.emit();
      },
      command,
    );
  }

  get connectionCredentials() {
    return { ...this.credentials };
  }

  async initialize(discoverDefault = true) {
    try {
      await this.storage.load();
      if (!this.closed) {
        this.tryingDefault =
          discoverDefault && !this.storage.profile.hasConnectionSelection;
        this.start(
          !this.storage.profile.connectionError &&
            (this.tryingDefault ||
              Boolean(this.storage.settings.connectionMode)),
        );
        if (this.storage.profile.connectionError)
          this.reportSettingsError(this.storage.profile.connectionError);
      }
    } catch (error) {
      if (!this.closed) {
        this.start(false);
        this.reportSettingsError(error);
      }
    }
  }

  reportSettingsError(error: unknown) {
    this.state.settingsError = errorText(error, this.state.settings.language);
    this.emit();
  }

  start(connect = true): void {
    this.state.settings = { ...this.storage.settings };
    this.showPreferenceIssue();
    if (connect && this.state.settings.connectionMode) {
      this.lifecycle = new AbortController();
      void this.queueSettings(async () => {
        try {
          const saved = await this.storage.profile.credentials(
            this.state.settings.endpoint,
          );
          if (this.closed) return;
          this.credentials = saved;
          this.restart();
        } catch (error) {
          if (this.closed) return;
          this.restart(
            error instanceof UiError ? error : new UiError("apiTokenRequired"),
          );
          this.reportSettingsError(error);
        }
      });
    } else if (connect) this.restart();
    else {
      this.lifecycle = new AbortController();
      this.state.connection = "unconfigured";
      this.emit();
    }
    this.clock = setInterval(() => {
      this.tick();
      if (Date.now() - this.flushedAt < 1000) return;
      this.flushedAt = Date.now();
      void this.storage.flush().catch((error) => {
        this.reportSettingsError(
          new UiError("saveSettingsFailed", {
            error: errorText(error, this.state.settings.language),
          }),
        );
      });
    }, 100);
  }

  private restart(
    authError?: UiError,
    connect = true,
    verified?: ClientInfo,
  ): void {
    this.overviewWatch?.abort();
    this.overviewWatch = null;
    this.state.proactive = undefined;
    this.state.clientInfo = null;
    this.location?.disconnect();
    this.speech.reset();
    this.childWatch?.abort();
    for (const child of this.children.values()) child.stream?.abort();
    this.children.clear();
    this.childWatch = null;
    this.state.selectedAgentName = "Remy";
    this.state.agents = [];
    this.lifecycle?.abort();
    this.stream?.abort();
    this.generation++;
    this.remyConnection = "connecting";
    this.sessionIssue = null;
    this.model.clear();
    this.behavior?.reset();
    this.presentationController.reset();
    this.notificationPolicy.reset();
    this.notified.clear();
    this.systemReminders.clear();
    this.bubbles.clear();
    this.instantBubbles.clear();
    this.replayBubbles.clear();
    this.replay = null;
    this.replayRequest++;
    this.menuOpen = false;
    this.visibleReminder = null;
    this.state.surface = null;
    this.chatPending = null;
    this.pendingIssue = null;
    this.openedFile = undefined;
    this.state.documentTarget = null;
    this.state.focusTarget = null;
    this.scope = "";
    this.state.connection = authError
      ? "locked"
      : connect
        ? "connecting"
        : "unconfigured";
    this.state.credentialRequired = requiredCredential(authError);
    this.state.unreadableSessionId = undefined;
    this.connectionIssue = authError ?? null;
    this.lifecycle = new AbortController();
    const previous = this.running;
    const generation = this.generation;
    const signal = this.lifecycle.signal;
    if (connect && !authError)
      this.running = previous
        .catch(() => {})
        .then(() => this.connect(generation, signal, verified));
    this.emit();
  }

  private client(): ReMeClient {
    const generation = this.generation;
    return new ReMeClient(
      this.state.settings.endpoint,
      this.fetchRequest,
      this.credentials.apiToken,
      (error) => {
        if (!this.closed && generation === this.generation) this.restart(error);
      },
      this.credentials.platformToken,
    );
  }

  private async loadAgents(client: ReMeClient, signal: AbortSignal) {
    const version = ++this.agentListVersion;
    let backoff = 1000;
    while (!signal.aborted && version === this.agentListVersion) {
      try {
        const { items } = await client.call<{ items: AgentView[] }>(
          "list_agents",
          {},
          signal,
        );
        if (signal.aborted || version !== this.agentListVersion) return;
        this.state.agents = items;
        this.syncAgentSelection();
        this.emit();
        return;
      } catch {
        if (signal.aborted || version !== this.agentListVersion) return;
        await delay(backoff, signal).catch(() => {});
        backoff = Math.min(backoff * 2, 15000);
      }
    }
  }

  reconnect(): void {
    if (
      this.state.connection !== "reconnecting" &&
      this.remyConnection !== "reconnecting"
    )
      return;
    if (!this.state.clientInfo) this.state.connection = "connecting";
    this.remyConnection = "connecting";
    this.sessionIssue = null;
    this.connectionIssue = null;
    this.subscriptionAttempt?.abort();
    this.emit();
  }

  private async connect(
    generation: number,
    signal: AbortSignal,
    verified?: ClientInfo,
  ): Promise<void> {
    let attempt = 0;
    let recheckAt = 0;
    while (!signal.aborted) {
      const retry = new AbortController();
      this.subscriptionAttempt = retry;
      const subscription = AbortSignal.any([signal, retry.signal]);
      let checkingService = !this.state.clientInfo || Date.now() >= recheckAt;
      try {
        const client = this.client();
        if (checkingService) {
          const config =
            verified ?? (await readClientInfo(client, subscription));
          verified = undefined;
          subscription.throwIfAborted();
          checkingService = false;
          recheckAt = Date.now() + 30_000;
          if (this.tryingDefault) {
            await this.queueSettings(async () => {
              if (signal.aborted || !this.tryingDefault) return;
              const mode = connectionMode(client.endpoint);
              await this.storage.profile.saveConnection(
                client.endpoint,
                mode,
                {},
                true,
              );
              this.tryingDefault = false;
              this.state.settings = { ...this.storage.settings };
            });
            if (signal.aborted) return;
          }
          this.speech.configure(
            config.asr,
            config.tts,
            JSON.stringify([
              client.endpoint,
              config.workspace_dir,
              config.speech_revision,
            ]),
          );
          const scope = this.storage.scope(
            client.endpoint,
            config.workspace_dir,
          );
          if (this.scope && this.scope !== scope) {
            this.restart(undefined, true, config);
            return;
          }
          this.scope = scope;
          const first = !this.state.clientInfo;
          this.state.clientInfo = config;
          this.state.connection = "connected";
          if (config.location?.version === 1)
            this.location?.connect(scope, client, config.workspace_dir);
          else if (this.state.location) this.location?.disconnect();
          this.connectionIssue = null;
          this.emit();
          if (first && config.jobs.includes("list_agents"))
            void this.loadAgents(client, signal);
          if (!config.jobs.includes("watch_agent_session")) {
            this.remyConnection = "error";
            this.sessionIssue = new UiError("missingJob", {
              job: "watch_agent_session",
            });
            this.emit();
            return;
          }
        }
        await client.stream(
          "watch_agent_session",
          { agent_name: "Remy" },
          subscription,
          (chunk) => {
            if (subscription.aborted || generation !== this.generation) return;
            if (chunk.chunk_type === "error") {
              if (typeof chunk.chunk === "string") throw new Error(chunk.chunk);
              throw new UiError("subscriptionError");
            }
            if (chunk.chunk_type !== "data" || !chunk.chunk) return;
            const previous = this.model.sessionId;
            const event = this.model.apply(chunk.chunk);
            if (event.type === "heartbeat") return;
            if (event.type === "history_unavailable") {
              this.remyConnection = "error";
              this.state.unreadableSessionId = event.session_id;
              this.sessionIssue = new UiError("historyUnavailable");
              this.emit();
              return;
            }
            this.state.unreadableSessionId = undefined;
            const live = this.ready && previous === this.model.sessionId;
            if (previous !== this.model.sessionId) {
              this.speech.reset();
              this.behavior?.reset();
              this.presentationController.reset();
              this.notificationPolicy.reset();
              this.notified.clear();
              this.systemReminders.clear();
              this.bubbles.clear();
              this.instantBubbles.clear();
              this.replayBubbles.clear();
              this.replay = null;
              this.replayRequest++;
              this.menuOpen = false;
              this.visibleReminder = null;
              this.state.focusTarget = null;
            }
            this.presentationController.observe(
              this.model.activities.Remy,
              live,
            );
            this.behavior?.observe(this.model.activities, live, Date.now());
            this.remyConnection = "connected";
            this.sessionIssue = null;
            const notice = this.notificationPolicy.observe(
              this.model.activities.Remy,
              live,
              this.notificationEligible(),
              Date.now(),
              this.state.settings.language,
            );
            if (
              notice &&
              this.model.sessionId &&
              !this.notified.has(notice.id)
            ) {
              this.notified.add(notice.id);
              this.notifications?.show(
                {
                  ...notice,
                  scope: this.scope,
                  sessionId: this.model.sessionId,
                },
                () => {},
              );
            }
            if (event.type === "snapshot") {
              if (live) {
                for (const message of this.model.messages)
                  this.speech.observe(message);
              } else this.speech.baseline(this.model.messages);
              this.observeMessages(this.model.messages, !live);
            } else {
              this.observeMessages(event.messages, false);
              for (const message of event.messages)
                this.speech.observe(message);
            }
            if (live) this.speech.finish(this.model.activities.Remy);
            this.syncPending(this.model, this.chatPending);
            this.reconcilePending();
            attempt = 0;
            const pendingNotice = this.pendingNotice;
            if (pendingNotice) {
              this.pendingNotice = null;
              this.openNotice(pendingNotice);
            }
            this.tick();
            this.emit();
          },
        );
        if (!signal.aborted) throw new UiError("subscriptionEnded");
      } catch (error) {
        if (signal.aborted) return;
        if (retry.signal.aborted) continue;
        console.warn("Remy subscription failed:", error);
        this.remyConnection = "reconnecting";
        this.speech.cancel();
        this.state.unreadableSessionId = undefined;
        this.sessionIssue = error;
        if (checkingService) {
          this.state.connection = "reconnecting";
          this.connectionIssue = error;
        }
        this.emit();
        try {
          await delay(
            Math.min(30_000, 1_000 * 2 ** Math.min(attempt++, 5)),
            subscription,
          );
        } catch {
          if (signal.aborted) return;
        }
      }
    }
  }

  private presentation(): Presentation | undefined {
    if (!this.scope || !this.model.sessionId) return;
    return this.storage.presentation(`${this.scope}:${this.model.sessionId}`);
  }

  private notificationMessage(
    id: string | undefined,
  ): AgentMessage | undefined {
    return this.model.messages.find((message) => message.id === id);
  }

  private notificationMessages(): AgentMessage[] {
    return this.model.messages.filter(
      (message) =>
        message.source === "proactive" &&
        message.role === "assistant" &&
        message.completed &&
        message.content.trim().length > 0,
    );
  }

  private notificationPresentation(
    message: AgentMessage,
  ): Presentation | undefined {
    const session = message.origin_session_id ?? this.model.sessionId;
    return this.scope && session
      ? this.storage.presentation(`${this.scope}:${session}`)
      : undefined;
  }

  private observeMessages(messages: AgentMessage[], snapshot: boolean): void {
    const current = this.presentation();
    const initialize = new Set<Presentation>();
    for (const message of messages) {
      if (
        message.source !== "proactive" ||
        message.role !== "assistant" ||
        !message.completed
      )
        continue;
      const presentation = this.notificationPresentation(message);
      if (!presentation) continue;
      const baseline =
        snapshot &&
        !presentation.initialized &&
        message.delivery !== "immediate";
      if (snapshot) initialize.add(presentation);
      if (!Object.hasOwn(presentation.receipts, message.id)) {
        presentation.receipts[message.id] = {
          presented: baseline,
          userRead: false,
        };
        this.storage.changed();
      }
    }
    if (snapshot && current) initialize.add(current);
    for (const presentation of initialize) {
      if (!presentation.initialized) {
        presentation.initialized = true;
        this.storage.changed();
      }
    }
  }

  private tick(): void {
    const now = Date.now();
    this.synchronize();
    this.speech.tick(now);
    const notificationStatus = this.notifications?.status() ?? "unavailable";
    let settingsChanged =
      notificationStatus !== this.state.systemNotificationStatus;
    this.state.systemNotificationStatus = notificationStatus;
    if (
      this.state.settings.quietUntil &&
      this.state.settings.quietUntil <= now
    ) {
      this.state.settings.quietUntil = 0;
      this.storage.changed();
      settingsChanged = true;
    }
    const quiet = this.state.settings.quietUntil > now;
    this.instantBubbles.retain(
      new Set(
        this.model.messages
          .filter(
            (message) =>
              message.delivery === "immediate" && message.notification_eligible,
          )
          .map((message) => message.id),
      ),
    );
    if (this.bubbles.active) {
      const active = this.model.messages.find(
        (message) => message.id === this.bubbles.active?.id,
      );
      if (!active || !active.notification_eligible)
        this.bubbles.dismiss(this.bubbles.active.id);
    }
    for (const message of this.notificationMessages()) {
      if (
        message.delivery !== "immediate" &&
        (message.origin_session_id ?? this.model.sessionId) !==
          this.model.sessionId
      )
        continue;
      const receipt =
        this.notificationPresentation(message)?.receipts[message.id];
      if (
        !receipt ||
        receipt.suppressed ||
        (receipt.userRead && !receipt.snoozeUntil)
      )
        continue;
      if (
        !message.notification_eligible ||
        (quiet && (!receipt.presented || receipt.snoozeUntil))
      ) {
        receipt.suppressed = true;
        this.bubbles.dismiss(message.id);
        this.instantBubbles.dismiss(message.id);
        this.storage.changed();
        continue;
      }
      if (receipt.snoozeUntil && receipt.snoozeUntil > now) continue;
      if (!receipt.presented || receipt.snoozeUntil)
        (message.delivery === "immediate"
          ? this.instantBubbles
          : this.bubbles
        ).offer({
          id: message.id,
          text: message.content,
          snoozed: Boolean(receipt.snoozeUntil),
        });
    }
    const before = surfaceKey(this.state.surface);
    const system = this.notificationEligible();
    const companion =
      this.companionVisible &&
      this.companionReady &&
      this.state.settings.companionReminders &&
      !quiet &&
      !(
        this.state.chatFocused &&
        this.state.activePage === "remy" &&
        this.remyConversationVisible
      );
    const replay = this.replayBubbles.tick(
      now,
      this.menuOpen ||
        !this.companionVisible ||
        !this.companionReady ||
        Boolean(this.behavior?.dragging),
    );
    const immediate = this.instantBubbles.tick(
      now,
      this.menuOpen ||
        Boolean(replay) ||
        !(system || companion) ||
        Boolean(this.behavior?.dragging) ||
        !this.ready,
    );
    const ordinary = this.bubbles.tick(
      now,
      this.menuOpen ||
        Boolean(replay) ||
        !(system || companion) ||
        Boolean(this.behavior?.dragging) ||
        Boolean(this.chatPending?.streaming) ||
        this.behavior?.foregroundActive ||
        (!system && this.presentationController.foregroundActive) ||
        this.model.status === "active" ||
        !this.ready ||
        Boolean(immediate),
    );
    const reminder = immediate ?? ordinary;
    const delivery = reminder && this.systemReminders.get(reminder.id);
    const message = reminder && this.notificationMessage(reminder.id);
    const receipt =
      message && this.notificationPresentation(message)?.receipts[message.id];
    const sendToSystem =
      system &&
      !replay &&
      reminder &&
      receipt &&
      !delivery &&
      (!receipt.presented || receipt.snoozeUntil) &&
      this.visibleReminder?.id !== reminder.id;
    const bubble =
      replay ??
      (companion && !sendToSystem && delivery !== "pending" ? reminder : null);
    this.visibleReminder = bubble;
    this.resolvePresentation();
    this.bubbles.holdForSpeech(
      Boolean(
        bubble &&
        this.state.speech.playback?.messageId === bubble.id &&
        this.state.speech.playback.phase !== "error",
      ),
      now,
    );
    this.instantBubbles.holdForSpeech(
      Boolean(
        immediate &&
        this.state.speech.playback?.messageId === immediate.id &&
        this.state.speech.playback.phase !== "error",
      ),
      now,
    );
    this.replayBubbles.holdForSpeech(
      Boolean(
        replay &&
        this.state.speech.playback?.messageId === replay.id &&
        this.state.speech.playback.phase !== "error",
      ),
      now,
    );
    if (
      !this.menuOpen &&
      this.state.speech.playback?.kind === "reminder" &&
      this.state.speech.playback.phase !== "error" &&
      (this.state.surface?.kind !== "message" ||
        this.state.speech.playback.messageId !== this.state.surface.message.id)
    )
      this.speech.stop();
    if (sendToSystem)
      this.submitSystemReminder(
        reminder,
        immediate ? this.instantBubbles : this.bubbles,
        receipt,
        now,
      );
    const previous = this.state.behavior;
    this.resolveBehavior();
    if (
      before !== surfaceKey(this.state.surface) ||
      settingsChanged ||
      previous !== this.state.behavior
    )
      this.emit();
  }

  private submitSystemReminder(
    reminder: Reminder,
    queue: BubbleQueue,
    receipt: Receipt,
    now: number,
  ): void {
    const sessionId = this.model.sessionId;
    if (!sessionId || !this.notifications) return;
    const scope = this.scope;
    this.systemReminders.set(reminder.id, "pending");
    this.notifications.show(
      {
        id: `reminder:${sessionId}:${reminder.id}:${reminder.presentationId}`,
        scope,
        sessionId:
          this.notificationMessage(reminder.id)?.origin_session_id ?? sessionId,
        messageId: reminder.id,
        expiresAt: now + 24 * 60 * 60_000,
        title: translate(this.state.settings.language, "reminderTitle"),
        body: reminder.text.replace(/\s+/g, " ").slice(0, 140),
      },
      (submitted) => {
        if (
          this.closed ||
          scope !== this.scope ||
          sessionId !== this.model.sessionId
        )
          return;
        if (submitted) {
          this.systemReminders.delete(reminder.id);
          queue.presented(reminder.id, reminder.presentationId, Date.now());
          this.recordPresentation(receipt);
          queue.dismiss(reminder.id);
        } else if (
          this.companionVisible &&
          this.state.settings.companionReminders
        ) {
          this.systemReminders.set(reminder.id, "failed");
        } else {
          this.systemReminders.delete(reminder.id);
          receipt.suppressed = true;
          queue.dismiss(reminder.id);
          this.storage.changed();
        }
      },
    );
  }

  private emit(): void {
    this.state.connections = this.storage.profile.connections;
    this.state.settingsRevision = this.storage.profile.revision;
    this.syncOverview();
    this.state.revision++;
    this.synchronize();
    this.resolvePresentation();
    this.resolveBehavior();
    this.publish(this.state);
  }

  private syncOverview(): void {
    const active =
      this.state.activePage === "tasks" &&
      this.state.connection === "connected" &&
      !this.closed;
    if (!active) {
      this.overviewWatch?.abort();
      this.overviewWatch = null;
      if (this.state.proactive?.live)
        this.state.proactive = {
          ...this.state.proactive,
          live: false,
          actions: [],
        };
      return;
    }
    if (
      this.overviewWatch ||
      !this.state.clientInfo?.jobs.includes("watch_proactive_overview")
    )
      return;
    const controller = new AbortController();
    this.overviewWatch = controller;
    const signal = AbortSignal.any([controller.signal, this.lifecycle!.signal]);
    let issue: string | null = null;
    this.overviewWatching = watchProactiveOverview(this.client(), {
      signal,
      onError: (error) => {
        issue = errorText(error, this.state.settings.language);
      },
      onChange: (model, actions) => {
        if (signal.aborted || this.overviewWatch !== controller) return;
        if (model.live) issue = null;
        if (model.overview) {
          this.agentListVersion++;
          this.state.agents = model.overview.agents;
          this.syncAgentSelection();
        }
        const retained = this.state.proactive?.live
          ? this.state.proactive.actions
          : [];
        this.state.proactive = {
          overview: model.overview ?? this.state.proactive?.overview ?? null,
          live: model.live,
          asOf: model.asOf ?? this.state.proactive?.asOf ?? null,
          // Preserve short actions across batched React renders and desktop IPC patches.
          actions: model.live ? [...retained, ...actions].slice(-48) : [],
          error: issue,
          sequence: ++this.overviewSequence,
        };
        this.emit();
      },
    });
  }

  private synchronize(): void {
    this.state.chatConnection =
      this.state.connection === "connected"
        ? this.remyConnection
        : this.state.connection;
    this.state.chatError = this.sessionIssue
      ? errorText(this.sessionIssue, this.state.settings.language)
      : "";
    this.state.pending = this.chatPending;
    this.state.sessionId = this.model.sessionId;
    this.state.status = this.model.status;
    const notifications = this.notificationMessages();
    this.state.reminders = displayMessages(
      {
        sessionId: this.model.sessionId,
        messages: notifications,
        pending: null,
      },
      undefined,
      this.state.settings.language,
    );
    this.state.readMessageIds = notifications
      .filter(
        (message) =>
          this.notificationPresentation(message)?.receipts[message.id]
            ?.userRead,
      )
      .map((message) => message.id);
    this.state.unread = this.state.reminders.filter(
      (message) => !this.state.readMessageIds.includes(message.id),
    ).length;
    this.state.connectionError =
      this.connectionIssue === null
        ? ""
        : errorText(this.connectionIssue, this.state.settings.language);
    if (this.chatPending && this.pendingIssue !== null)
      this.chatPending.error = errorText(
        this.pendingIssue,
        this.state.settings.language,
      );
    const pending = this.chatPending;
    const inputs = [
      this.model.messages,
      this.model.sessionId,
      this.model.activities.Remy,
      this.state.settings.language,
      pending?.id,
      pending?.turnId,
      pending?.sessionId,
      pending?.outcome,
      pending?.streaming,
      pending?.reconnecting,
      pending?.error,
      pending?.createdAt,
      pending?.assistantCreatedAt,
    ];
    if (inputs.some((value, index) => value !== this.messageInputs[index])) {
      this.messageInputs = inputs;
      this.state.messages = displayMessages(
        {
          sessionId: this.model.sessionId,
          messages: this.model.messages,
          pending,
        },
        this.model.activities.Remy,
        this.state.settings.language,
      );
    }
    const selected = this.state.selectedAgentName ?? "Remy";
    const child = this.children.get(selected);
    this.state.taskRunStatus = undefined;
    this.state.taskRunId = undefined;
    this.state.newerTaskRun = false;
    if (selected !== "Remy" && child) {
      const runId = child.model.agent?.run_id;
      const latestRunId = child.model.latestTaskRunId;
      const activity = child.model.activities[selected];
      const taskRun = activity?.source === "task";
      if (taskRun && child.connected && activity.phase !== "completed") {
        const notice = activityNotice(activity, this.state.settings.language);
        this.state.taskRunStatus = {
          ...notice,
          text: translate(
            this.state.settings.language,
            activity.phase === "failed"
              ? "taskRunFailed"
              : activity.phase === "interrupted"
                ? "taskRunInterrupted"
                : "taskRunInProgress",
          ),
        };
      }
      this.state.newerTaskRun = Boolean(latestRunId && latestRunId !== runId);
      this.state.taskRunId = runId ?? undefined;
      this.state.sessionId = child.model.sessionId;
      this.state.status = child.connected ? child.model.status : "error";
      this.state.pending = child.pending;
      this.state.messages = displayMessages(
        {
          sessionId: this.state.sessionId,
          messages: child.model.messages,
          pending: child.pending,
          reply: child.reply,
          task: true,
        },
        child.pending || taskRun ? undefined : activity,
        this.state.settings.language,
      );
      this.state.chatConnection = child.connected
        ? "connected"
        : child.error
          ? "error"
          : "connecting";
      this.state.chatError = "";
      if (child.error)
        this.state.chatError = errorText(
          child.error,
          this.state.settings.language,
        );
    }
  }

  private resolvePresentation(): void {
    if (this.menuOpen && this.companionVisible) {
      this.state.surface = {
        kind: "menu",
        id: `companion-menu:${this.menuSequence}`,
        text: "Remy",
      };
      return;
    }
    if (
      this.visibleReminder &&
      this.replay &&
      this.visibleReminder === this.replayBubbles.active
    ) {
      this.state.surface = {
        kind: "message",
        message: displayMessages(
          {
            sessionId: this.model.sessionId,
            messages: [this.replay.message],
            pending: null,
          },
          undefined,
          this.state.settings.language,
        )[0],
        target: this.replay.target,
        canSnooze: false,
        presentationId: this.visibleReminder.presentationId,
        paused: this.visibleReminder.paused,
      };
      return;
    }
    const instant =
      this.visibleReminder === this.instantBubbles.active &&
      this.state.reminders.find(
        (message) => message.id === this.visibleReminder?.id,
      );
    if (instant && this.visibleReminder) {
      this.state.surface = {
        kind: "message",
        target: { kind: "message", id: instant.id },
        canSnooze: true,
        message: instant,
        presentationId: this.visibleReminder.presentationId,
        paused: this.visibleReminder.paused,
      };
      return;
    }
    this.state.surface = this.presentationController.resolve(
      this.state,
      this.model.activities,
      this.visibleReminder,
      this.companionVisible && this.companionReady,
      Boolean(this.behavior?.dragging),
    );
  }

  private resolveBehavior(): void {
    if (!this.behavior) return;
    this.state.behavior = this.behavior.resolve(
      {
        ...this.state,
        reminderId:
          this.state.surface?.kind === "message" &&
          this.state.surface.message.source === "proactive"
            ? this.state.surface.message.id
            : null,
      },
      this.companionVisible && this.companionReady,
    );
  }

  private notificationEligible(): boolean {
    return (
      !this.closed &&
      this.state.settings.notifications &&
      this.notifications?.status() === "available" &&
      this.ready &&
      !this.state.chatFocused &&
      this.state.settings.quietUntil <= Date.now()
    );
  }

  openNotice(notice: SystemNotice): boolean {
    if (
      this.closed ||
      (notice.expiresAt !== undefined && notice.expiresAt <= Date.now()) ||
      (this.scope && notice.scope !== this.scope)
    )
      return false;
    if (!this.ready) {
      this.pendingNotice = notice;
      return true;
    }
    const message = this.notificationMessage(notice.messageId);
    this.openAgent("Remy");
    this.focus(
      !notice.messageId
        ? { kind: "conversation" }
        : message &&
            (notice.sessionId === this.model.sessionId ||
              notice.sessionId === message.origin_session_id)
          ? { kind: "message", id: message.id }
          : {
              kind: "reminders",
              id: notice.messageId,
              sessionId: notice.sessionId,
            },
    );
    return true;
  }

  bubbleShown(sessionId: string, id: string, presentationId: number): void {
    if (
      this.closed ||
      !this.companionVisible ||
      !this.companionReady ||
      this.state.surface?.kind !== "message" ||
      this.state.surface.message.source !== "proactive" ||
      this.state.surface.message.id !== id
    )
      return;
    if (
      this.replay &&
      sessionId === this.model.sessionId &&
      this.replayBubbles.presented(id, presentationId, Date.now())
    ) {
      const original =
        this.replay.target.kind === "message"
          ? this.notificationMessage(id)
          : undefined;
      const receipt =
        original && this.notificationPresentation(original)?.receipts[id];
      if (receipt) {
        receipt.presented = true;
        delete receipt.snoozeUntil;
        this.bubbles.dismiss(id);
        this.instantBubbles.dismiss(id);
        this.storage.changed();
      }
      this.speech.speak(this.replay.message, "reminder");
      return;
    }
    if (this.confirmPresentation(sessionId, id, presentationId)) {
      const message = this.notificationMessage(id);
      if (message) {
        const settings = this.state.settings;
        if (
          message.delivery === "immediate" &&
          settings.voiceEnabled &&
          settings.voiceReminders &&
          settings.voiceVolume > 0 &&
          !this.state.speech.capture
        )
          this.speech.stop();
        this.speech.speak(message, "reminder");
      }
    }
  }

  private confirmPresentation(
    sessionId: string,
    id: string,
    presentationId: number,
  ): boolean {
    const message = this.notificationMessage(id);
    if (
      sessionId !== this.model.sessionId ||
      !message ||
      !message.notification_eligible ||
      !(
        this.instantBubbles.active?.id === id
          ? this.instantBubbles
          : this.bubbles
      ).presented(id, presentationId, Date.now())
    )
      return false;
    const receipt =
      message && this.notificationPresentation(message)?.receipts[id];
    if (!receipt) return false;
    this.systemReminders.delete(id);
    this.recordPresentation(receipt);
    return true;
  }

  private recordPresentation(receipt: Receipt): void {
    receipt.presented = true;
    delete receipt.snoozeUntil;
    this.storage.changed();
  }

  openItem(target: ItemTarget): void {
    validateItemTarget(target);
    this.openAgent(target.kind === "mail" ? target.agentName : "Remy");
    this.focus(target);
  }

  private focus(target: NonNullable<StudioState["focusTarget"]>): void {
    this.state.focusTarget = target;
    this.state.focusRequest++;
    this.tick();
    this.emit();
  }

  setChatVisible(visible: boolean): void {
    this.state.chatVisible = visible;
    if (!visible) {
      this.state.chatFocused = false;
      this.documentRequest++;
      this.speech.cancelCapture();
      if (this.state.speech.playback?.kind === "manual") this.speech.stop();
    }
    this.tick();
    this.emit();
  }

  setRemyConversationVisible(visible: boolean): void {
    this.remyConversationVisible = visible;
    this.tick();
  }

  setChatFocused(focused: boolean): void {
    this.state.chatFocused = focused;
    if (!focused && this.state.speech.capture?.phase === "recording")
      this.speech.cancelCapture();
    if (focused) this.behavior?.touch();
    this.tick();
    this.emit();
  }

  setMenuOpen(open: boolean): void {
    if (open) this.menuSequence++;
    this.menuOpen = open && this.companionVisible;
    this.tick();
    this.emit();
  }

  interact(): void {
    this.behavior?.touch();
    this.tick();
  }
  drag(phase: "start" | "move" | "end"): void {
    if (this.behavior) this.behavior.dragging = phase === "move";
    this.behavior?.touch();
    this.tick();
  }
  preview(clip: string): void {
    this.behavior?.play(clip);
    this.tick();
  }
  reportPlayback(id: number, status: PlaybackStatus): void {
    this.behavior?.report(id, status);
    this.tick();
  }

  setCompanionVisible(visible: boolean): void {
    if (!visible) this.menuOpen = false;
    this.companionVisible = visible;
    this.tick();
  }

  setCompanionReady(ready: boolean): void {
    this.companionReady = ready;
    this.tick();
  }

  private queueSettings(operation: () => Promise<void>): Promise<void> {
    const write = this.settingsWrites.then(operation);
    this.settingsWrites = write.catch(() => {});
    return write;
  }

  updateConnection(target: ConnectionUpdate): Promise<void> {
    return this.queueSettings(async () => {
      if (!this.lifecycle || this.closed) throw new UiError("closed");
      const signal = this.lifecycle.signal;
      const endpoint = normalizeEndpoint(target.endpoint);
      const profile = this.storage.profile;
      const existing = profile.connections[endpoint];
      if (target.type === "connection.add" && existing)
        throw new UiError("connectionExists");
      if (target.type !== "connection.add" && !existing)
        throw new UiError("invalidEndpoint");

      const changes = target.type === "connection.connect" ? undefined : target;
      const mode = existing?.mode ?? changes?.mode ?? profile.modeAt(endpoint);
      if (
        !profile.allowsConnection(mode) ||
        (mode !== "selfHosted" && mode !== profile.modeAt(endpoint))
      )
        throw new UiError("invalidEndpoint");
      const hasTokens =
        changes?.token !== undefined || changes?.platformToken !== undefined;
      if (
        target.type === "connection.edit" &&
        !hasTokens &&
        target.name !== undefined
      ) {
        await profile.rename(endpoint, target.name);
        this.emit();
        return;
      }
      const active =
        this.state.settings.connectionMode && this.state.settings.endpoint;
      const activate =
        target.type === "connection.connect" ||
        (target.type === "connection.add" &&
          (target.activate || !active || !profile.settings.connectionMode)) ||
        active === endpoint;
      if (activate) this.requireIdleConnection();
      const supplied = {
        apiToken: changes?.token?.trim(),
        platformToken: changes?.platformToken?.trim(),
      };
      const saved = await profile.credentials(endpoint, supplied);
      const info = await this.verifyConnection(endpoint, saved, signal);
      if (activate) this.requireIdleConnection();
      await profile.saveConnection(
        endpoint,
        mode,
        supplied,
        activate,
        changes?.name,
      );
      if (this.closed) return;
      if (activate) this.activate(endpoint, mode, saved, info);
      else this.emit();
    });
  }

  private async verifyConnection(
    endpoint: string,
    saved: Credentials,
    signal: AbortSignal,
  ) {
    const { apiToken: token, platformToken } = saved;
    if (platformToken && !cloudProvider(endpoint))
      throw new UiError("invalidEndpoint");
    const candidate = new ReMeClient(
      endpoint,
      this.fetchRequest,
      token,
      undefined,
      platformToken,
    );
    return readClientInfo(candidate, signal);
  }

  private requireIdleConnection() {
    if (
      this.chatPending?.streaming ||
      [...this.children.values()].some((child) => child.pending?.streaming)
    )
      throw new UiError("stopBeforeEndpoint");
  }

  private showPreferenceIssue() {
    const issue =
      this.storage.profile.connectionError ??
      this.storage.profile.preferenceError;
    this.state.settingsError =
      issue && errorText(issue, this.state.settings.language);
  }

  private activate(
    endpoint: string,
    mode: Settings["connectionMode"],
    saved: Credentials,
    verified?: ClientInfo,
  ) {
    this.tryingDefault = false;
    this.state.settings = {
      ...this.storage.settings,
      endpoint,
      connectionMode: mode,
    };
    this.showPreferenceIssue();
    this.credentials = saved;
    this.restart(undefined, Boolean(mode), verified);
  }

  resetSettings(revision: number) {
    return this.queueSettings(async () => {
      if (this.closed) throw new UiError("closed");
      this.requireIdleConnection();
      await this.storage.profile.reset(revision);
      const { endpoint, connectionMode } = this.storage.settings;
      this.activate(endpoint, connectionMode ?? null, {
        apiToken: "",
        platformToken: "",
      });
    });
  }

  forgetConnection(address: string) {
    return this.queueSettings(async () => {
      const endpoint = normalizeEndpoint(address);
      const active =
        this.state.settings.connectionMode &&
        endpoint === this.state.settings.endpoint;
      if (active) this.requireIdleConnection();
      await this.storage.profile.forget(endpoint);
      if (!active) {
        this.emit();
        return;
      }
      const next = this.storage.settings;
      try {
        const credentials = await this.storage.profile.credentials(
          next.endpoint,
        );
        this.activate(next.endpoint, next.connectionMode ?? null, credentials);
      } catch (error) {
        this.activate(next.endpoint, next.connectionMode ?? null, {
          apiToken: "",
          platformToken: "",
        });
        this.reportSettingsError(error);
      }
    });
  }

  refreshSettings() {
    return this.queueSettings(async () => {
      if (this.closed || !this.lifecycle) return;
      const previous = this.state.settings;
      const changed = await this.storage.profile.load();
      const next = this.storage.settings;
      const connectionChanged =
        previous.endpoint !== next.endpoint ||
        previous.connectionMode !== next.connectionMode;
      if (!changed && !connectionChanged && !this.state.settingsError) return;
      this.state.settings = {
        ...next,
        endpoint: previous.endpoint,
        connectionMode: previous.connectionMode,
      };
      if (this.storage.profile.connectionError)
        throw this.storage.profile.connectionError;
      const credentials = next.connectionMode
        ? await this.storage.profile.credentials(next.endpoint)
        : { apiToken: "", platformToken: "" };
      if (
        connectionChanged ||
        credentials.apiToken !== this.credentials.apiToken ||
        credentials.platformToken !== this.credentials.platformToken
      ) {
        this.requireIdleConnection();
        const verified = next.connectionMode
          ? await this.verifyConnection(
              next.endpoint,
              credentials,
              this.lifecycle.signal,
            )
          : undefined;
        if (!this.closed)
          this.activate(
            next.endpoint,
            next.connectionMode,
            credentials,
            verified,
          );
      }
      this.showPreferenceIssue();
      this.emit();
    });
  }

  settings(update: SettingsUpdate): Promise<void> {
    return this.queueSettings(() => this.applySettings(update));
  }

  private async applySettings(update: SettingsUpdate): Promise<void> {
    if (this.closed) throw new UiError("closed");
    if ("endpoint" in update || "connectionMode" in update)
      throw new UiError("invalidAction");
    if (
      update.scale !== undefined &&
      (!Number.isFinite(update.scale) ||
        update.scale < 0.7 ||
        update.scale > 1.5)
    )
      throw new UiError("invalidScale");
    if (
      update.quietUntil !== undefined &&
      (!Number.isFinite(update.quietUntil) ||
        update.quietUntil < 0 ||
        update.quietUntil > Date.now() + 86_400_000)
    )
      throw new UiError("invalidQuiet");
    if (
      (update.activityLevel !== undefined &&
        !activityLevels.includes(update.activityLevel)) ||
      (update.sleepMinutes !== undefined &&
        !sleepDurations.includes(update.sleepMinutes))
    )
      throw new UiError("invalidAnimationSettings");
    if (
      update.theme !== undefined &&
      !["system", "light", "dark"].includes(update.theme)
    )
      throw new UiError("invalidTheme");
    if (
      update.transparentBackground !== undefined &&
      typeof update.transparentBackground !== "boolean"
    )
      throw new UiError("invalidTransparency");
    if (update.language !== undefined && !languages.includes(update.language))
      throw new UiError("invalidLanguage");
    if (
      (update.notifications !== undefined &&
        typeof update.notifications !== "boolean") ||
      (update.companionReminders !== undefined &&
        typeof update.companionReminders !== "boolean")
    )
      throw new UiError("invalidNotifications");
    for (const key of [
      "voiceAutoSend",
      "voiceEnabled",
      "voiceReplies",
      "voiceReminders",
    ] as const)
      if (update[key] !== undefined && typeof update[key] !== "boolean")
        throw new UiError("invalidVoiceSettings");
    if (
      update.voiceVolume !== undefined &&
      (!Number.isFinite(update.voiceVolume) ||
        update.voiceVolume < 0 ||
        update.voiceVolume > 1)
    )
      throw new UiError("invalidVoiceSettings");
    await this.storage.profile.preferences(update);
    if (this.closed) return;
    this.state.settings = {
      ...this.storage.settings,
      endpoint: this.state.settings.endpoint,
      connectionMode: this.state.settings.connectionMode,
    };
    this.showPreferenceIssue();
    this.tick();
    this.emit();
  }

  markRead(sessionId: string, ids: string[]): void {
    if (
      !this.state.chatVisible ||
      !this.state.chatFocused ||
      this.state.activePage !== "remy"
    )
      return;
    const messages: AgentMessage[] = [];
    const focus = this.state.focusTarget;
    for (const id of ids.slice(0, 100)) {
      const message = this.notificationMessage(id);
      if (
        message &&
        (message.origin_session_id ?? this.model.sessionId) === sessionId
      )
        messages.push(message);
      else if (
        this.scope &&
        focus?.kind === "reminders" &&
        focus.sessionId === sessionId &&
        focus.id === id
      ) {
        const receipt = this.storage.presentation(`${this.scope}:${sessionId}`)
          .receipts[id];
        if (receipt && !receipt.userRead) {
          receipt.userRead = true;
          delete receipt.snoozeUntil;
          this.storage.changed();
        }
      }
    }
    this.readMessages(messages);
  }

  private readMessages(messages: AgentMessage[]): void {
    let changed = false;
    for (const message of messages) {
      const id = message.id;
      const receipt = this.notificationPresentation(message)?.receipts[id];
      if (!receipt || receipt.userRead) continue;
      receipt.userRead = true;
      if (this.systemReminders.get(id) === "failed")
        this.systemReminders.delete(id);
      changed = true;
      delete receipt.snoozeUntil;
      if (this.bubbles.active?.id !== id) this.bubbles.dismiss(id);
      if (this.instantBubbles.active?.id !== id)
        this.instantBubbles.dismiss(id);
    }
    if (!changed) return;
    this.storage.changed();
    this.tick();
    this.emit();
  }

  selectPage(page: StudioPage): void {
    this.documentRequest++;
    if (page !== "knowledge") this.openedFile = undefined;
    this.state.activePage = page;
    this.syncAgentSelection();
    if (page !== "remy") this.speech.cancelCapture();
    this.tick();
    this.emit();
  }

  async workspace(request: WorkspaceRequest) {
    if (!this.lifecycle || this.closed) throw new UiError("closed");
    if (this.state.connection === "unconfigured")
      throw new UiError("selectConnection");
    if (this.state.connection === "locked")
      throw new UiError("apiTokenRequired");
    const signal = this.lifecycle.signal;
    if (
      (request.type === "load" || request.type === "image") &&
      this.openedFile?.type === request.type &&
      this.openedFile.path === request.path
    ) {
      const { response } = this.openedFile;
      this.openedFile = undefined;
      return response;
    }
    if (request.type === "save" && request.path === this.openedFile?.path)
      this.openedFile = undefined;
    const response = await requestWorkspace(this.client(), request, signal);
    signal.throwIfAborted();
    if (
      request.type === "backend" &&
      request.action === "health_check" &&
      response.answer === true
    ) {
      const endpoint = normalizeEndpoint(request.endpoint);
      if (endpoint === this.state.settings.endpoint) this.restart();
      else if (request.followReplacement)
        await this.queueSettings(async () => {
          signal.throwIfAborted();
          const mode =
            this.state.settings.connectionMode === "selfHosted"
              ? "selfHosted"
              : this.storage.profile.modeAt(endpoint);
          const saved = await this.storage.profile.credentials(endpoint);
          const verified = await this.verifyConnection(endpoint, saved, signal);
          this.requireIdleConnection();
          await this.storage.profile.saveConnection(endpoint, mode, {}, true);
          this.activate(endpoint, mode, saved, verified);
        });
    }
    return response;
  }

  markAllRead(): void {
    this.readMessages(this.notificationMessages());
  }

  async openDocument(path: string): Promise<boolean> {
    if (typeof path !== "string" || path.length > 8192)
      throw new UiError("invalidWorkspaceRequest");
    const target = resolveWorkspaceFile(
      path,
      this.state.clientInfo?.workspace_dir,
    );
    if (!target) throw new UiError("invalidWorkspaceRequest");
    const request = ++this.documentRequest;
    const generation = this.generation;
    this.openedFile = undefined;
    const type = /\.(png|jpe?g|webp|gif|bmp)$/i.test(target) ? "image" : "load";
    const response = await this.workspace({ type, path: target });
    if (
      this.closed ||
      generation !== this.generation ||
      request !== this.documentRequest
    )
      return false;
    this.openedFile = { type, path: target, response };
    this.state.documentTarget = {
      path: target,
      request: (this.state.documentTarget?.request ?? 0) + 1,
    };
    this.selectPage("knowledge");
    return true;
  }

  async item(target: ItemTarget): Promise<AgentMessage> {
    validateItemTarget(target);
    if (this.closed) throw new UiError("itemUnavailable");
    if (target.kind === "message") {
      const message = this.notificationMessage(target.id);
      if (
        !message ||
        message.role !== "assistant" ||
        !message.completed ||
        !message.content
      )
        throw new UiError("itemUnavailable");
      return message;
    }
    const generation = this.generation;
    const response = await this.workspace({
      type: "reminder",
      agentName: target.agentName,
      id: target.id,
    });
    const mail = response.answer as TaskReminder;
    if (
      this.closed ||
      generation !== this.generation ||
      !mail?.message ||
      mail.id !== target.id
    )
      throw new UiError("itemUnavailable");
    return {
      id: mail.id,
      role: "assistant",
      source: "proactive",
      content: mail.message,
      completed: true,
      created_at: mail.delivered_at ?? mail.created_at,
      session_id: this.model.sessionId ?? "",
      turn_id: null,
      origin_session_id: null,
      outcome: "completed",
      error: null,
      delivery: "idle",
      notification_eligible: false,
      items: [],
    };
  }

  async remind(target: ItemTarget): Promise<boolean> {
    const request = ++this.replayRequest;
    const message = await this.item(target);
    if (request !== this.replayRequest) return false;
    this.replayBubbles.clear();
    this.replay = { target, message };
    this.replayBubbles.offer({ id: message.id, text: message.content });
    this.tick();
    this.emit();
    return true;
  }

  async explain(target: ItemTarget): Promise<void> {
    validateItemTarget(target);
    const generation = this.generation;
    const sessionId = this.model.sessionId;
    const message =
      target.kind === "message" && !this.notificationMessage(target.id)
        ? readRemyReminder(
            (
              await this.workspace({
                type: "reminder",
                agentName: "Remy",
                id: target.id,
              })
            ).answer,
            target.id,
          )
        : await this.item(target);
    if (generation !== this.generation || sessionId !== this.model.sessionId)
      throw new UiError("itemUnavailable");
    await this.send(
      translate(this.state.settings.language, "explainItemQuery", {
        content: message.content,
      }),
      true,
    );
  }

  speakMessage(id: string): void {
    const selected = this.state.selectedAgentName ?? "Remy";
    const message =
      selected === "Remy"
        ? this.replayBubbles.active?.id === id
          ? this.replay?.message
          : this.notificationMessage(id)
        : this.children
            .get(selected)
            ?.model.messages.find((message) => message.id === id);
    if (!message || message.role !== "assistant" || !message.completed)
      throw new UiError("speechNoText");
    const displayed = this.state.messages.find((item) => item.id === id);
    this.speech.speak(
      displayed
        ? { ...message, content: replyText(displayed), items: [] }
        : message,
    );
  }

  bubbleAction(
    id: string,
    action: "dismiss" | "snooze" | "pause",
    paused = false,
  ): void {
    if (this.replayBubbles.active?.id === id) {
      if (action === "snooze") return;
      if (action === "pause") this.replayBubbles.pause(id, paused, Date.now());
      else {
        this.replayBubbles.dismiss(id);
        if (this.state.speech.playback?.messageId === id) this.speech.stop();
      }
      this.tick();
      this.emit();
      return;
    }
    if (
      this.state.surface?.kind === "message" &&
      this.state.surface.message.source === "chat"
    ) {
      if (action === "snooze") return;
      if (!this.presentationController.action(id, action, paused)) return;
      if (action === "dismiss" && this.state.speech.playback?.messageId === id)
        this.speech.stop();
      this.tick();
      this.emit();
      return;
    }
    const queue =
      this.instantBubbles.active?.id === id
        ? this.instantBubbles
        : this.bubbles;
    if (id !== queue.active?.id) return;
    if (action === "pause") queue.pause(id, paused, Date.now());
    else {
      if (this.state.speech.playback?.messageId === id) this.speech.stop();
      const message = this.notificationMessage(id);
      const receipt: Receipt | undefined =
        message && this.notificationPresentation(message)?.receipts[id];
      if (receipt) {
        receipt.presented = true;
        if (action === "snooze") {
          receipt.snoozeUntil = Date.now() + 10 * 60_000;
          this.systemReminders.delete(id);
        }
        this.storage.changed();
      }
      queue.dismiss(id);
    }
    this.tick();
    this.emit();
  }

  private syncAgentSelection(): void {
    const agents = this.state.agents ?? [];
    if (
      this.state.activePage !== "tasks" ||
      !agents.some((agent) => agent.agent_name === this.state.selectedAgentName)
    )
      this.activateAgent("Remy");
  }

  selectAgent(agentName: string | null): void {
    if (agentName === null) {
      if (this.state.activePage === "tasks") {
        this.activateAgent("Remy");
        this.emit();
      }
      return;
    }
    this.openAgent(agentName);
    this.emit();
  }

  selectLatestTaskSession(): void {
    const agentName = this.state.selectedAgentName;
    const child = agentName ? this.children.get(agentName) : undefined;
    if (!agentName || !child || !this.state.newerTaskRun)
      throw new UiError("invalidAction");
    if (child.pending?.streaming) throw new UiError("busy");
    this.location?.query();
    this.speech.cancel();
    this.startChildWatch(agentName);
    this.emit();
  }

  private openAgent(agentName: string): void {
    this.documentRequest++;
    if (
      !(this.state.agents ?? []).some(
        (agent) => agent.agent_name === agentName,
      ) &&
      agentName !== "Remy"
    )
      throw new UiError("invalidAction");
    this.state.activePage = agentName === "Remy" ? "remy" : "tasks";
    this.activateAgent(agentName);
  }

  private activateAgent(agentName: string): void {
    if (this.state.selectedAgentName === agentName) return;
    this.speech.cancel();
    this.state.selectedAgentName = agentName;
    this.messageInputs = [];
    this.state.focusTarget = null;
    this.childWatch?.abort();
    if (agentName !== "Remy") {
      if (!this.children.has(agentName))
        this.children.set(agentName, {
          model: new SessionModel(),
          pending: null,
          reply: emptyReply(),
          error: null,
          connected: false,
        });
      this.startChildWatch(agentName);
    }
  }

  private startChildWatch(agentName: string): void {
    this.childWatch?.abort();
    const child = this.children.get(agentName)!;
    if (!child.pending?.streaming) {
      child.model.clear();
      child.pending = null;
      child.reply = emptyReply();
    }
    child.connected = false;
    child.error = null;
    const controller = new AbortController();
    this.childWatch = controller;
    const signal = AbortSignal.any([controller.signal, this.lifecycle!.signal]);
    this.childWatching = this.watchChild(agentName, signal);
  }

  private async watchChild(
    agentName: string,
    signal: AbortSignal,
  ): Promise<void> {
    const child = this.children.get(agentName)!;
    let runId = child.model.agent?.run_id;
    let backoff = 1000;
    while (!signal.aborted) {
      try {
        await this.client().stream(
          "watch_agent_session",
          { agent_name: agentName, ...(runId ? { run_id: runId } : {}) },
          signal,
          (chunk) => {
            if (signal.aborted) return;
            if (chunk.chunk_type === "error")
              throw new Error(String(chunk.chunk));
            if (chunk.chunk_type !== "data") return;
            const event = child.model.apply(chunk.chunk);
            if (event.type === "heartbeat") return;
            if (event.type === "history_unavailable") {
              child.connected = false;
              child.error = new UiError("historyUnavailable");
              this.emit();
              return;
            }
            runId ??= event.agent.run_id;
            if (
              child.pending?.outcome === "completed" &&
              this.acceptedReply(child.model, child.pending)
            ) {
              child.pending = null;
            }
            backoff = 1000;
            child.connected = true;
            child.error = null;
            this.emit();
          },
        );
        if (!signal.aborted) throw new UiError("subscriptionEnded");
      } catch (error) {
        if (signal.aborted) return;
        child.connected = false;
        child.error = error;
        this.emit();
        try {
          await delay(backoff, signal);
          backoff = Math.min(backoff * 2, 30000);
        } catch {
          return;
        }
      }
    }
  }

  private async streamReply(
    client: ReMeClient,
    agentName: string,
    pending: PendingTurn,
    signal: AbortSignal,
    onChunk: (chunk: StreamChunk) => void,
  ) {
    const body = {
      ...(agentName === "Remy" ? {} : { agent_name: agentName }),
      query: pending.query,
      ...(pending.runId ? { run_id: pending.runId } : {}),
    };
    if (!this.state.clientInfo?.jobs.includes("cancel_agent_turn"))
      return client.stream("ask_agent", body, signal, onChunk);
    let resume = false;
    let backoff = 500;
    for (;;) {
      try {
        await client.stream(
          "ask_agent",
          {
            ...body,
            request_id: pending.id,
            resume,
            ...(resume && pending.runId && pending.turnId
              ? { resume_turn_id: pending.turnId }
              : {}),
          },
          signal,
          (chunk) => {
            pending.reconnecting = false;
            onChunk(chunk);
          },
        );
        return;
      } catch (error) {
        if (
          signal.aborted ||
          !(error instanceof UiError) ||
          !(
            error.key === "streamInterrupted" ||
            error.key === "idleConnection" ||
            (error.key === "httpError" &&
              [408, 425, 429, 500, 502, 503, 504].includes(
                Number(error.values.status),
              ))
          )
        )
          throw error;
        pending.reconnecting = true;
        this.emit();
        await delay(backoff, signal);
        resume = true;
        backoff = Math.min(backoff * 2, 10000);
      }
    }
  }

  private async sendChild(agentName: string, query: string): Promise<void> {
    const child = this.children.get(agentName);
    if (
      !child?.connected ||
      !child.model.agent?.run_id ||
      !child.model.sessionId ||
      child.model.status === "not_loaded" ||
      !this.lifecycle ||
      !query.trim() ||
      query.length > 100000
    )
      throw new UiError("sessionUnavailable");
    if (child.pending?.streaming) throw new UiError("busy");
    const generation = this.generation;
    const client = this.client();
    const lifecycle = this.lifecycle.signal;
    this.speech.cancel();
    const pending: PendingTurn = {
      id: randomUUID(),
      query: query.trim(),
      createdAt: new Date().toISOString(),
      sessionId: child.model.sessionId,
      runId: child.model.agent.run_id,
      streaming: true,
    };
    child.pending = pending;
    child.reply = emptyReply();
    const controller = new AbortController();
    child.stream = controller;
    this.emit();
    const sending = (async () => {
      try {
        await this.streamReply(
          client,
          agentName,
          pending,
          AbortSignal.any([controller.signal, lifecycle]),
          (chunk) => {
            if (generation !== this.generation) return;
            const progress = (child.reply = reduceReply(child.reply, chunk));
            if (progress.turn_id)
              pending.assistantCreatedAt ??=
                progress.created_at ?? new Date().toISOString();
            Object.assign(pending, {
              turnId: progress.turn_id ?? undefined,
              outcome: progress.outcome ?? undefined,
              sessionId: progress.session_id || pending.sessionId,
            });
            this.emit();
          },
        );
        checkReply(child.reply);
      } catch (error) {
        pending.outcome = failureOutcome(
          pending.outcome,
          error,
          controller.signal.aborted,
        );
        pending.error = errorText(
          controller.signal.aborted ? new UiError("interrupted") : error,
          this.state.settings.language,
        );
      } finally {
        if (generation !== this.generation) return;
        pending.reconnecting = false;
        pending.streaming = false;
        if (
          pending.outcome === "completed" &&
          this.acceptedReply(child.model, pending)
        )
          child.pending = null;
        child.stream = undefined;
        this.emit();
      }
    })();
    child.sending = sending;
    await sending;
  }

  async newSession(expectedSessionId?: string): Promise<void> {
    const generation = this.generation;
    if ((this.state.selectedAgentName ?? "Remy") !== "Remy")
      throw new UiError("invalidAction");
    await this.settingsWrites;
    if (generation !== this.generation) throw new UiError("sessionUnavailable");
    if (
      !this.scope ||
      !this.lifecycle ||
      this.lifecycle.signal.aborted ||
      this.chatPending?.streaming
    )
      throw new UiError("sessionBusy");
    // Reported activity also includes reminder work. The service owns the Chat lock.
    this.speech.cancel();
    await this.client().call(
      "create_chat_session",
      { expected_session_id: expectedSessionId },
      this.lifecycle.signal,
    );
    if (generation !== this.generation) throw new UiError("sessionUnavailable");
    this.chatPending = null;
    this.emit();
  }

  async send(query: string, explain = false): Promise<void> {
    const agentName = explain
      ? "Remy"
      : (this.state.selectedAgentName ?? "Remy");
    const generation = this.generation;
    await this.settingsWrites;
    if (generation !== this.generation) throw new UiError("sessionUnavailable");
    if (agentName !== "Remy") return this.sendChild(agentName, query);
    query = query.trim();
    if (!query || query.length > 100_000) throw new UiError("invalidQuery");
    // A readable Remy snapshot can also report errors from earlier background work.
    if (
      !this.state.clientInfo?.jobs.includes("ask_agent") ||
      this.closed ||
      !this.ready
    )
      throw new UiError("sessionUnavailable");
    if (this.chatPending?.streaming || this.model.status === "active")
      throw new UiError("busy");
    if (!explain) this.location?.query();
    this.speech.cancel();
    const pending: PendingTurn = {
      id: randomUUID(),
      query,
      createdAt: new Date().toISOString(),
      sessionId: this.model.sessionId,
      streaming: true,
    };
    this.chatPending = pending;
    if (explain) {
      this.openAgent("Remy");
      this.state.focusTarget = { kind: "conversation" };
      this.state.focusRequest++;
    } else {
      this.state.focusTarget = null;
    }
    this.pendingIssue = null;
    const controller = new AbortController();
    this.stream = controller;
    let progress = emptyReply();
    this.tick();
    this.emit();
    try {
      await this.streamReply(
        this.client(),
        agentName,
        pending,
        AbortSignal.any([controller.signal, this.lifecycle!.signal]),
        (chunk) => {
          if (generation !== this.generation) return;
          progress = reduceReply(progress, chunk);
          if (progress.turn_id)
            pending.assistantCreatedAt ??=
              progress.created_at ?? new Date().toISOString();
          if (this.chatPending !== pending) return;
          Object.assign(pending, {
            turnId: progress.turn_id ?? undefined,
            outcome: progress.outcome ?? undefined,
            sessionId: progress.session_id || pending.sessionId,
          });
          this.syncPending(this.model, pending);
          this.emit();
        },
      );
      checkReply(progress);
    } catch (error) {
      if (generation === this.generation && this.chatPending === pending) {
        pending.outcome = failureOutcome(
          pending.outcome,
          error,
          controller.signal.aborted,
        );
        this.pendingIssue = controller.signal.aborted
          ? new UiError("interrupted")
          : error;
      }
    } finally {
      if (generation === this.generation && this.chatPending === pending) {
        pending.reconnecting = false;
        pending.streaming = false;
        this.stream = null;
        this.emit();
        this.reconcilePending();
        this.tick();
        this.emit();
      }
    }
  }

  private syncPending(model: SessionModel, pending: PendingTurn | null): void {
    if (!pending?.turnId) return;
    const message = this.acceptedReply(model, pending);
    if (message && (!pending.outcome || pending.outcome === "completed")) {
      pending.outcome = message.outcome ?? "completed";
      pending.error = undefined;
      if (pending === this.chatPending) this.pendingIssue = null;
    }
  }

  private reconcilePending(): void {
    const pending = this.chatPending;
    const native = this.acceptedReply(this.model, pending);
    if (!pending || !native) return;
    if (
      this.state.focusTarget?.kind === "message" &&
      this.state.focusTarget.id === `local-assistant:${pending.id}`
    ) {
      this.state.focusTarget = { kind: "message", id: native.id };
      this.state.focusRequest++;
    }
    this.chatPending = null;
  }

  private acceptedReply(
    model: SessionModel,
    pending: PendingTurn | null,
  ): AgentMessage | undefined {
    if (
      !pending?.turnId ||
      pending.streaming ||
      pending.outcome === "waiting" ||
      (model.agent?.agent_type === "chat" && model.status === "active")
    )
      return;
    const replies = model.messages.filter(
      (message) =>
        message.role === "assistant" && message.turn_id === pending.turnId,
    );
    if (!replies.length || !replies.every((message) => message.completed))
      return;
    return replies.find(
      (message) =>
        message.error ||
        (message.outcome &&
          ["completed", "failed", "interrupted"].includes(message.outcome)),
    );
  }

  async stopReply(): Promise<void> {
    const agent = this.state.selectedAgentName ?? "Remy";
    const child = this.children.get(agent);
    const pending = agent === "Remy" ? this.chatPending : child?.pending;
    const stream = agent === "Remy" ? this.stream : child?.stream;
    if (agent === "Remy") this.speech.cancel();
    if (!pending?.streaming || !stream) return;
    if (this.state.clientInfo?.jobs.includes("cancel_agent_turn"))
      await this.client().call(
        "cancel_agent_turn",
        { agent_name: agent, request_id: pending.id },
        this.lifecycle!.signal,
      );
    stream.abort();
  }

  async close(): Promise<void> {
    this.closed = true;
    this.childWatch?.abort();
    for (const child of this.children.values()) child.stream?.abort();
    clearInterval(this.clock);
    this.lifecycle?.abort();
    this.overviewWatch?.abort();
    this.stream?.abort();
    this.generation++;
    await this.location?.close();
    await this.speech.close();
    await this.settingsWrites;
    await this.running;
    await this.childWatching;
    await this.overviewWatching;
    await Promise.allSettled(
      [...this.children.values()].map((child) => child.sending),
    );
    await this.storage.flush();
  }
}
