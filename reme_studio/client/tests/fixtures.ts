import { contract } from "./contract-fixture.ts";
import type {
  AgentMessage,
  AgentView,
  AgentSnapshot,
  ClientInfo,
} from "../src/wire.ts";

export function agent(
  name = "Remy",
  sessionId: string | null = "session",
): AgentView {
  return {
    ...contract.agent,
    agent_name: name,
    session_id: sessionId,
    run_id: name !== "Remy" && sessionId ? `run-${sessionId}` : null,
    agent_type: name === "Remy" ? "chat" : "event",
    directory: `reme_agents/${name}`,
    memory_path: name === "Remy" ? `reme_agents/${name}/MEMORY.md` : null,
    task_path: name === "Remy" ? null : `reme_agents/${name}/TASK.md`,
  };
}

export function message(fields: Partial<AgentMessage> = {}): AgentMessage {
  return { ...contract.messages[0], items: [], ...fields };
}

export function snapshot(
  messages: AgentMessage[] = [],
  sessionId = "session",
  name = "Remy",
): AgentSnapshot {
  return {
    type: "snapshot",
    agent: agent(name, sessionId),
    latest_task_run_id: name === "Remy" ? null : `run-${sessionId}`,
    messages,
    activities: {},
  };
}

export const clientInfo: ClientInfo = {
  workspace_dir: "/test-workspace",
  timezone: "Asia/Shanghai",
  resource_dir: "resource",
  accept_resource_uploads: false,
  resource_upload_handoffs: false,
  daily_dir: "daily",
  digest_dir: "digest",
  project_dir: "project",
  tag_key: "memory_tags",
  jobs: [
    "watch_agent_session",
    "ask_agent",
    "read_agent_session",
    "create_chat_session",
    "list_task_reminders",
    "read_agent_reminder",
    "list_agent_inbox",
  ],
  asr: false,
  tts: false,
  speech_revision: "fixture",
};
