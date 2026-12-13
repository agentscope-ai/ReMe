import type {
  AgentMessage,
  TranscriptItem,
  SessionStatus,
  AgentView,
  ClientInfo,
} from "./wire.ts";
export type {
  AgentMessage,
  AgentEvent,
  AgentView,
  ClientInfo,
  ClientActivity,
  Activities,
  SessionStatus,
  TranscriptItem,
  ItemStatus,
  TextItem,
  SummaryItem,
  ToolAction,
  ToolItem,
  ArtifactItem,
} from "./wire.ts";

export interface AnimationIntent {
  id: number;
  clip: string;
  mode: "once" | "loop" | "hold";
  startedAt?: number;
  segment?: "enter" | "hold" | "exit";
}

export interface Behavior {
  animation: AnimationIntent;
  label: string;
}

export type PlaybackStatus = "started" | "ended" | "failed";

export interface StatusNotice {
  kind: "status";
  id: string;
  text: string;
  tone: "working" | "waiting" | "success" | "error";
  messageId?: string;
}

export interface DisplayMessage {
  id: string;
  turnId?: string;
  originSessionId?: string;
  createdAt?: string | null;
  role: "user" | "assistant";
  source: "chat" | "proactive";
  content: string;
  items?: TranscriptItem[];
  completed: boolean;
  streaming: boolean;
  status: StatusNotice | null;
  error?: string;
  taskInput?: boolean;
}

export interface MessageBubble {
  kind: "message";
  message: DisplayMessage;
  target: ItemTarget;
  canSnooze: boolean;
  presentationId: number;
  paused: boolean;
}

export type CompanionSurface =
  MessageBubble | StatusNotice | { kind: "menu"; id: string; text: string };

export type ItemTarget =
  | { kind: "message"; id: string }
  | { kind: "mail"; id: string; agentName: string };

export type ItemAction = "open" | "remind" | "explain" | "copy";

export interface StreamChunk {
  chunk_type: string;
  chunk: unknown;
  done?: boolean;
}

export interface Receipt {
  userRead: boolean;
  presented: boolean;
  suppressed?: boolean;
  snoozeUntil?: number;
}

export interface Presentation {
  initialized: boolean;
  receipts: Record<string, Receipt>;
}

export const activityLevels = ["calm", "normal", "lively"] as const;
export const sleepDurations: readonly number[] = [5, 15, 30, 0];

export const dialogueSources = ["codex", "claude_code"] as const;
export type DialogueSource = (typeof dialogueSources)[number];

export interface Settings {
  connectionMode?: import("./settings.ts").ConnectionMode | null;
  language: Language;
  theme: "system" | "light" | "dark";
  transparentBackground: boolean;
  endpoint: string;
  scale: number;
  activityLevel: (typeof activityLevels)[number];
  sleepMinutes: number;
  quietUntil: number;
  notifications: boolean;
  companionReminders: boolean;
  voiceAutoSend: boolean;
  voiceEnabled: boolean;
  voiceReplies: boolean;
  voiceReminders: boolean;
  voiceVolume: number;
  anchor?: { x: number; y: number };
  companionVisible?: boolean;
  windowBounds?: { x: number; y: number; width: number; height: number };
}

export type SettingsUpdate = Partial<
  Omit<
    Settings,
    | "connectionMode"
    | "endpoint"
    | "anchor"
    | "windowBounds"
    | "companionVisible"
  >
>;
export const WORKBENCH_PAGES = [
  "remy",
  "tasks",
  "notebook",
  "knowledge",
  "settings",
] as const;
export type StudioPage = (typeof WORKBENCH_PAGES)[number];

export interface PendingTurn {
  runId?: string;
  id: string;
  query: string;
  createdAt?: string;
  assistantCreatedAt?: string;
  outcome?: NonNullable<AgentMessage["outcome"]>;
  sessionId: string | null;
  turnId?: string;
  streaming: boolean;
  reconnecting?: boolean;
  error?: string;
}

export interface StudioState {
  revision: number;
  selectedAgentName?: string;
  agents?: AgentView[];
  proactive?: {
    overview: import("./wire.ts").ProactiveOverview | null;
    /** Bounded recent actions; renderers baseline on mount and deduplicate by ID. */
    actions: import("./wire.ts").OverviewTransition[];
    sequence: number;
    live: boolean;
    asOf: string | null;
    error: string | null;
  };
  collector?: {
    scope: string;
    sources: DialogueSource[];
    available: boolean;
    phase?: "starting" | "running" | "retrying";
  };
  connection:
    | "unconfigured"
    | "connecting"
    | "connected"
    | "reconnecting"
    | "locked"
    | "error";
  connectionError: string;
  chatConnection: StudioState["connection"];
  chatError: string;
  unreadableSessionId?: string;
  settingsError?: string;
  settingsRevision: number;
  connections: Record<string, ConnectionSummary>;
  credentialRequired?: "instance" | "platform";
  settings: Settings;
  clientInfo: ClientInfo | null;
  location?: import("./location.ts").LocationState;
  sessionId: string | null;
  status: SessionStatus | null;
  messages: DisplayMessage[];
  taskRunId?: string;
  newerTaskRun?: boolean;
  taskRunStatus?: StatusNotice;
  reminders: DisplayMessage[];
  pending: PendingTurn | null;
  surface: CompanionSurface | null;
  unread: number;
  readMessageIds: string[];
  activePage: StudioPage;
  documentTarget: { path: string; request: number } | null;
  chatVisible: boolean;
  chatFocused: boolean;
  systemNotificationStatus: import("./notifications.ts").SystemNotificationStatus;
  focusTarget:
    | ItemTarget
    | { kind: "conversation" }
    | { kind: "reminders"; id: string; sessionId: string }
    | null;
  focusRequest: number;
  behavior: Behavior;
  speech: SpeechState;
}

export interface SpeechState {
  asr: boolean;
  tts: boolean;
  ready: boolean;
  capture: {
    id: string;
    phase: "starting" | "recording" | "transcribing";
  } | null;
  playback: {
    id: number;
    messageId: string;
    kind: "manual" | "reply" | "reminder";
    phase: "loading" | "playing" | "error";
    part: number;
    total: number;
    preparing?: number;
  } | null;
  error: ErrorData | null;
}

export interface SpeechAudio {
  audio: string;
  format: "wav" | "mp3" | "pcm" | "opus";
  sample_rate: number;
}

/** Safe to send to the renderer. Credential values stay in the settings backend. */
export interface ConnectionSummary {
  mode: import("./settings.ts").ConnectionMode;
  name?: string;
  builtIn?: boolean;
  hasApiToken: boolean;
  hasPlatformToken: boolean;
}

export type ConnectionUpdate =
  | { type: "connection.connect"; endpoint: string }
  | {
      type: "connection.add" | "connection.edit";
      activate?: boolean;
      name?: string;
      mode?: import("./settings.ts").ConnectionMode;
      endpoint: string;
      token?: string;
      platformToken?: string;
    };

export type StudioAction =
  | ConnectionUpdate
  | { type: "connection.forget"; endpoint: string }
  | { type: "settings.reset"; revision: number }
  | { type: "settings.reload" }
  | { type: "connection.retry" }
  | ({
      type: "location.update";
      scope: string;
    } & import("./location.ts").LocationSettings)
  | { type: "speech.ready"; ready: boolean; token: string }
  | { type: "speech.capture"; id: string }
  | { type: "speech.recording"; id: string }
  | { type: "speech.cancel"; id: string }
  | { type: "speech.speak"; sessionId: string; messageId: string }
  | { type: "speech.stop" }
  | { type: "speech.retry" }
  | { type: "speech.clearError" }
  | { type: "speech.report"; id: number; status: PlaybackStatus }
  | { type: "interaction" }
  | { type: "item.action"; target: ItemTarget; action: ItemAction }
  | { type: "remy.conversation"; visible: boolean }
  | { type: "chat.send"; query: string }
  | { type: "chat.stop" }
  | { type: "page.select"; page: StudioPage }
  | { type: "agent.select"; agentName: string | null }
  | { type: "task.session.latest" }
  | { type: "agent.reveal"; agentName: string }
  | { type: "session.new"; expectedSessionId?: string }
  | { type: "messages.read"; sessionId: string; ids: string[] }
  | { type: "items.read" }
  | ({ type: "settings.update" } & SettingsUpdate)
  | { type: "document.open"; path: string }
  | { type: "clipboard.copy"; text: string }
  | { type: "link.open"; url: string; sourcePath?: string };

export type StudioCommand =
  | { type: "settings.open" }
  | { type: "speech.play"; id: number; audio: SpeechAudio }
  | { type: "speech.stop"; id: number };

export interface StudioApi {
  action(action: StudioAction): Promise<ErrorData | null>;
  workspace(
    request: WorkspaceRequest,
  ): Promise<JobResponse | { error: ErrorData }>;
  transcribe(request: {
    id: string;
    audio: Uint8Array;
  }): Promise<
    { text: string; error?: never } | { error: ErrorData; text?: never }
  >;
  onCommand(callback: (command: StudioCommand) => void): () => void;
}

export interface JobResponse<T = unknown> {
  success: boolean;
  answer: T;
  metadata: Record<string, unknown>;
}

export interface FileSearchHit {
  path: string;
  version: string;
  score: number;
  coverage: number;
  truncated: boolean;
  passages: {
    start_line: number;
    end_line: number;
    matched_lines: number[];
    content: string;
  }[];
}

export type WorkspaceRequest =
  | import("./connectors.ts").ConnectorRequest
  | import("./backend.ts").BackendRequest
  | import("./tasks.ts").TaskRequest
  | import("./notebook.ts").NotebookRequest
  | {
      type: "outbox";
      agentName: string;
      state?: ReminderState;
      offset?: number;
      limit?: number;
    }
  | { type: "reminder"; agentName: string; id: string }
  | {
      type: "inbox";
      agentName: string;
      state?: EventState;
      offset?: number;
      limit?: number;
    }
  | { type: "list"; path: string; includeHidden?: boolean }
  | { type: "resolveWikiLink"; source: string; target: string }
  | { type: "load"; path: string }
  | { type: "save"; path: string; content: string; expectedMtime: string }
  | { type: "save"; path: string; content: string; expectedVersion: string }
  | { type: "image"; path: string }
  | { type: "tags"; page: number }
  | { type: "tagFiles"; tags: string[]; path: string; page: number }
  | { type: "search"; query: string; tags: string[]; path: string };

export interface TagFiles {
  total_files: number;
  total_pages: number;
  page: number;
  items: { path: string; tags: string[] }[];
}
import type { ErrorData, Language } from "./i18n.ts";

export type ReminderState = "all" | "pending" | "processed";
export type EventState = ReminderState | "processing";

export interface TaskReminder {
  id: string;
  from_agent_name: string;
  priority: "P0" | "P1" | "P2";
  message: string;
  created_at: string;
  delivered_at: string | null;
  read_at: string | null;
}

export interface InputEvent {
  event: {
    id: string;
    event_ts: string;
    source: string;
    description: string;
    paths: string[];
    metadata: Record<string, unknown>;
  };
  state: Exclude<EventState, "all">;
  consume_ts: string | null;
}

export interface ResourcePage<T> {
  items: T[];
  total: number;
  offset: number;
  limit: number;
}
