import type {
  AgentView,
  ProactiveRuntimeSettings as WireSettings,
} from "./wire.ts";

export type TaskAgentType = Exclude<AgentView["agent_type"], "chat">;
export type ProactiveRuntimeSettings = Omit<
  WireSettings,
  "interval_minutes" | "event_trigger" | "path_keywords"
> &
  Partial<
    Pick<WireSettings, "interval_minutes" | "event_trigger" | "path_keywords">
  >;

export function taskSettings(status: AgentView): ProactiveRuntimeSettings {
  return {
    enabled: status.enabled,
    schedule: status.schedule,
    min_trigger_interval_seconds: status.min_trigger_interval_seconds,
    event_trigger: status.event_trigger,
    path_keywords: status.path_keywords,
    notify_windows: status.notify_windows,
    ...(status.agent_type === "interval"
      ? { interval_minutes: status.interval_minutes ?? null }
      : {}),
  };
}

export function changedTaskSettings(
  before: ProactiveRuntimeSettings,
  after: ProactiveRuntimeSettings,
): Partial<ProactiveRuntimeSettings> {
  return Object.fromEntries(
    Object.entries(after).filter(
      ([key, value]) =>
        JSON.stringify(value) !==
        JSON.stringify(before[key as keyof ProactiveRuntimeSettings]),
    ),
  );
}

export type TaskRequest = { type: "task" } & (
  | {
      action: "create";
      agent_name: string;
      agent_type: TaskAgentType;
      task_description: string;
      project_name?: string;
      settings: ProactiveRuntimeSettings & { first_delay_minutes?: number };
    }
  | {
      action: "update";
      agent_name: string;
      settings: Partial<ProactiveRuntimeSettings> & {
        next_delay_minutes?: number;
      };
    }
);

/** Validate a task management request from the renderer. */
export function taskPayload(request: TaskRequest): object {
  const { action, agent_name } = request;
  if (action !== "create" && action !== "update")
    throw new Error("Invalid task action");
  const fields = [
    "type",
    "action",
    "agent_name",
    "settings",
    ...(action === "create"
      ? ["agent_type", "task_description", "project_name"]
      : []),
  ];
  if (Object.keys(request).some((key) => !fields.includes(key)))
    throw new Error("Invalid task field");
  if (
    typeof agent_name !== "string" ||
    !/^[\p{L}\p{N}_-]{1,80}$/u.test(agent_name) ||
    agent_name.toLowerCase() === "remy"
  )
    throw new Error("Invalid task name");
  const settings = request.settings;
  if (!settings || typeof settings !== "object")
    throw new Error("Invalid task settings");
  const shared = [
    "enabled",
    "schedule",
    "min_trigger_interval_seconds",
    "event_trigger",
    "path_keywords",
    "notify_windows",
  ];
  const keys = [
    ...shared,
    "interval_minutes",
    action === "create" ? "first_delay_minutes" : "next_delay_minutes",
  ];
  if (Object.keys(settings).some((key) => !keys.includes(key)))
    throw new Error("Invalid task setting");
  if (
    settings.path_keywords !== undefined &&
    (!Array.isArray(settings.path_keywords) ||
      settings.path_keywords.some(
        (keyword) => typeof keyword !== "string" || !keyword.trim(),
      ))
  )
    throw new Error("Invalid directory keywords");
  const body = { action, agent_name, ...settings };
  if (action === "update") {
    if (!Object.keys(settings).length) throw new Error("Empty task update");
    return body;
  }
  if (
    shared
      .filter((key) => !["event_trigger", "path_keywords"].includes(key))
      .some((key) => !(key in settings))
  )
    throw new Error("Incomplete task settings");
  const { agent_type, task_description } = request;
  if (!["event", "time", "interval"].includes(agent_type))
    throw new Error("Invalid task trigger type");
  if ((agent_type === "time") !== (typeof settings.schedule === "string"))
    throw new Error("Task schedule does not match its trigger type");
  if (
    (agent_type === "interval") !== "interval_minutes" in settings ||
    (agent_type !== "interval" && "first_delay_minutes" in settings)
  )
    throw new Error("Task interval does not match its trigger type");
  if (
    typeof task_description !== "string" ||
    !task_description.trim() ||
    task_description.length > 100000
  )
    throw new Error("Invalid task description");
  if (request.project_name !== undefined) {
    if (
      agent_type !== "event" ||
      !/^[\p{L}\p{N}_-]{1,80}$/u.test(request.project_name)
    )
      throw new Error("Invalid project name");
    return {
      ...body,
      agent_type,
      task_description,
      project_name: request.project_name,
      skills: ["project-memory", "manage-notebook"],
      job_tools: [
        "list_project_memory",
        "manage_notebook",
        "search_workspace",
        "submit_summary",
      ],
    };
  }
  return { ...body, agent_type, task_description };
}
