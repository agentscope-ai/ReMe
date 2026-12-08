import {
  translator,
  UiError,
  type Language,
  type TranslationKey,
} from "./i18n.ts";

export const DEFAULT_PROJECT = "default";
const projectWhitespace = /[\s\u001c-\u001f\u0085]/u;

function trimProject(value: string): string {
  // Match Python's Unicode whitespace and ASCII separators, plus BOM.
  let start = 0;
  let end = value.length;
  while (start < end && projectWhitespace.test(value[start])) start++;
  while (end > start && projectWhitespace.test(value[end - 1])) end--;
  return value.slice(start, end);
}

export function normalizeProject(value: string): string {
  return trimProject(value).toLowerCase().normalize("NFC") || DEFAULT_PROJECT;
}

/** Check one portable folder name, independently of the host operating system. */
export function projectNameError(value: string): TranslationKey | null {
  const name = normalizeProject(value);
  if (
    name === "." ||
    name === ".." ||
    name === ".lock" ||
    name === ".pending.json" ||
    name.startsWith(".notebook-") ||
    /[<>:"/\\|?*\u0000-\u001f]/u.test(name) ||
    name.endsWith(".") ||
    Array.from(name).some(
      (char) =>
        char.length === 1 &&
        char.charCodeAt(0) >= 0xd800 &&
        char.charCodeAt(0) <= 0xdfff,
    )
  )
    return "notebookProjectInvalidName";
  if (new TextEncoder().encode(name).length > 255)
    return "notebookProjectLongName";
  if (
    /^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³])$/.test(
      name.split(".", 1)[0].replace(/ +$/, "").toUpperCase(),
    )
  )
    return "notebookProjectReservedName";
  return null;
}

/** Translate the built-in project without changing user-owned project names. */
export function projectLabel(value: string, language: Language): string {
  const project = normalizeProject(value);
  return project === DEFAULT_PROJECT
    ? translator(language)("notebookDefaultProject")
    : project;
}

/** A localized default entered in a project field resolves to its stable value. */
export function projectValue(value: string, language: Language): string {
  return trimProject(value) === translator(language)("notebookDefaultProject")
    ? DEFAULT_PROJECT
    : normalizeProject(value);
}

export type NotebookKind = "todo" | "idea";
const todoStatuses = ["pending", "in_progress", "closed"] as const;
export type TodoStatus = (typeof todoStatuses)[number];

interface NotebookRecord {
  id: string;
  project: string;
  text: string;
  created_at?: string | null;
  closed_at?: string | null;
}

export type Idea = NotebookRecord;

export interface Todo extends NotebookRecord {
  status: TodoStatus;
  progress: { time: string; text: string }[];
  progress_count?: number;
  due_date?: string | null;
  source_idea?: string | null;
  close_note?: string | null;
}

export type NotebookItem = Todo | Idea;
export const isTodo = (item: NotebookItem): item is Todo => "status" in item;

export function splitNotebookText(text: string) {
  const [title, ...lines] = text.trim().split(/\r?\n/);
  return { title, body: lines.join("\n").trim() };
}

interface ListOptions {
  action: "list";
  project?: string;
  query?: string;
  scope?: "active" | "archive" | "all";
  offset?: number;
  limit?: number;
}

export interface NotebookProjects {
  items: { project: string; todo_count: number; idea_count: number }[];
  total: number;
}

interface ContentFields {
  project?: string;
  text?: string;
}

interface TodoFields extends ContentFields {
  status?: TodoStatus;
  due_date?: string | null;
  source_idea?: string | null;
  progress_text?: string;
  close_note?: string | null;
}

export type NotebookRecordRequest = { type: "notebook" } & (
  | ({ kind: "todo" } & (
      | (ListOptions & {
          status?: TodoStatus;
          source_idea?: string | null;
          order?: "due" | "created";
        })
      | { action: "get"; id: string }
      | ({ action: "create" } & TodoFields)
      | ({ action: "update"; id: string } & TodoFields)
    ))
  | ({ kind: "idea" } & (
      | ListOptions
      | { action: "get" | "archive" | "restore"; id: string }
      | ({ action: "create" } & ContentFields)
      | ({ action: "update"; id: string } & ContentFields)
    ))
);

export type NotebookRequest =
  | NotebookRecordRequest
  | { type: "notebook"; action: "list_projects"; scope?: ListOptions["scope"] };

/** Match the backend's action boundaries before accepting renderer IPC. */
export function notebookPayload(
  value: NotebookRequest,
): Record<string, unknown> {
  const kind = "kind" in value ? value.kind : undefined;
  const actions =
    value.action === "list_projects" && !("kind" in value)
      ? ["list_projects"]
      : kind === "todo"
        ? ["create", "list", "get", "update"]
        : kind === "idea"
          ? ["create", "list", "get", "update", "archive", "restore"]
          : [];
  if (value.type !== "notebook" || !actions.includes(value.action))
    throw new Error("Invalid notebook action");
  const fields =
    value.action === "list"
      ? [
          "project",
          "query",
          "scope",
          "offset",
          "limit",
          ...(kind === "todo" ? ["status", "source_idea", "order"] : []),
        ]
      : value.action === "list_projects"
        ? ["scope"]
        : value.action === "create" || value.action === "update"
          ? [
              "project",
              "text",
              ...(value.action === "update" ? ["id"] : []),
              ...(kind === "todo"
                ? [
                    "status",
                    "due_date",
                    "source_idea",
                    "progress_text",
                    "close_note",
                  ]
                : []),
            ]
          : ["id"];
  const body: Record<string, unknown> = { action: value.action };
  if (kind !== undefined) body.kind = kind;
  for (const [key, field] of Object.entries(value)) {
    if (key === "type" || key === "kind" || key === "action") continue;
    if (!fields.includes(key)) throw new Error("Invalid notebook field");
    if (key === "offset" || key === "limit") {
      if (
        !Number.isSafeInteger(field) ||
        (field as number) < (key === "limit" ? 1 : 0) ||
        (key === "limit" && (field as number) > 100)
      )
        throw new Error("Invalid notebook pagination");
    } else if (
      (key === "due_date" || key === "source_idea" || key === "close_note") &&
      field === null
    ) {
      body[key] = null;
      continue;
    } else if (
      typeof field !== "string" ||
      field.length > 100000 ||
      (["id", "text", "source_idea", "progress_text", "close_note"].includes(
        key,
      ) &&
        !field.trim())
    ) {
      throw new Error("Invalid notebook value");
    }
    if (key === "status" && !todoStatuses.includes(field as TodoStatus))
      throw new Error("Invalid notebook status");
    if (key === "order" && field !== "due" && field !== "created")
      throw new Error("Invalid notebook order");
    if (
      key === "scope" &&
      !["active", "archive", "all"].includes(field as string)
    )
      throw new Error("Invalid notebook scope");
    body[key] = key === "project" ? normalizeProject(field as string) : field;
  }
  if (
    ["get", "update", "archive", "restore"].includes(value.action) &&
    !body.id
  )
    throw new Error("Notebook id is required");
  if (value.action === "create" && !body.text && !body.source_idea)
    throw new Error("Notebook text is required");
  if (value.action === "update" && Object.keys(body).length < 4)
    throw new Error("Notebook update is empty");
  if ("close_note" in body && body.status !== "closed")
    throw new Error("A close note requires a closed todo");
  if (typeof body.project === "string") {
    const error = projectNameError(body.project);
    if (error) throw new UiError(error);
  }
  return body;
}
