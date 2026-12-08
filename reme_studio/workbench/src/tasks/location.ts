import {
  FileText,
  Inbox,
  MessageCircle,
  Send,
  SlidersHorizontal,
} from "lucide-react";

export const taskSections = [
  ["chat", "conversationTab", MessageCircle],
  ["document", "taskFileTab", FileText],
  ["inbox", "inbox", Inbox],
  ["outbox", "outbox", Send],
  ["manage", "settings", SlidersHorizontal],
] as const;
export type TaskSection = (typeof taskSections)[number][0];
export const taskDirectory = { section: "directory" } as const;
export type TaskLocation =
  | typeof taskDirectory
  | {
      section: "overview" | "source-create" | "remy-inbox" | "reminders";
    }
  | { section: "create"; trigger?: "event" | "time" }
  | { section: "source"; sourceId: string }
  | { section: TaskSection; agentName: string };
