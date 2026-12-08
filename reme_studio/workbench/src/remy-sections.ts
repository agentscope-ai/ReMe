import { Bell, BookOpenText, Inbox, MessageCircle } from "lucide-react";

export const remySections = [
  ["chat", "conversationTab", MessageCircle],
  ["reminders", "reminders", Bell],
  ["document", "memoryTab", BookOpenText],
  ["inbox", "inbox", Inbox],
] as const;
export type RemySection = (typeof remySections)[number][0];
